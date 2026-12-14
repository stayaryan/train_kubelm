"""Read-only local/Azure access, authentication, and bounded byte-range reads."""

from collections import OrderedDict
from contextlib import contextmanager
import io
import json
import subprocess
import sys


MIB = 1024 * 1024


class InspectionError(Exception):
    pass


class RangeReader(io.RawIOBase):
    """Seekable source with a small cache and a hard fetched-byte budget."""

    def __init__(self, size, fetch, budget, block_size=256 * 1024):
        super().__init__()
        self.size = size
        self.fetch = fetch
        self.budget = budget
        self.block_size = block_size
        self.position = 0
        self.fetched = 0
        self.cache = OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
            raise ValueError("Invalid seek mode")
        base = (0, self.position, self.size)[whence]
        if base + offset < 0:
            raise OSError("Negative seek position")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size is None or size < 0 else min(size, remaining)
        if size > self.budget:
            raise InspectionError("Requested read exceeds the source byte budget")
        chunks = []
        while size:
            start = (self.position // self.block_size) * self.block_size
            if start not in self.cache:
                length = min(self.block_size, self.size - start)
                if self.fetched + length > self.budget:
                    raise InspectionError("Source byte budget exhausted; inspection is incomplete")
                data = self.fetch(start, length)
                if len(data) != length:
                    raise InspectionError("Source returned a truncated range")
                self.fetched += length
                self.cache[start] = data
                if len(self.cache) > 8:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(start)
            block = self.cache[start]
            offset = self.position - start
            chunk = block[offset:offset + size]
            chunks.append(chunk)
            self.position += len(chunk)
            size -= len(chunk)
        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


@contextmanager
def open_local_source(path, budget):
    with path.open("rb") as stream:
        def fetch(offset, length):
            stream.seek(offset)
            return stream.read(length)

        with RangeReader(path.stat().st_size, fetch, budget) as source:
            yield source, {"source": str(path)}


@contextmanager
def open_azure_credential(subscription=None):
    # An explicit subscription scopes this command; it never changes the default.
    command = ["az", "account", "show", "--query", "{name:name,id:id}", "--output", "json"]
    if subscription:
        command.extend(["--subscription", subscription])
    account = subprocess.run(
        command,
        capture_output=True, text=True, check=False,
        shell=sys.platform == "win32",
    )
    if account.returncode:
        raise InspectionError("Azure CLI account check failed; verify existing az authentication")
    subscription = json.loads(account.stdout)
    if subscription["name"] != "Visual Studio Enterprise Subscription":
        raise InspectionError("Selected Azure subscription is not Visual Studio Enterprise Subscription")
    from azure.identity import AzureCliCredential

    credential = AzureCliCredential(subscription=subscription["id"])
    try:
        yield credential
    finally:
        credential.close()


@contextmanager
def open_azure_source(container, blob, budget, subscription=None):
    from azure.core import MatchConditions
    from azure.storage.blob import BlobClient

    with open_azure_credential(subscription) as credential:
        client = BlobClient(
            account_url="https://kubelmstorage01.blob.core.windows.net",
            container_name=container, blob_name=blob, credential=credential,
            logging_enable=False,
        )
        try:
            properties = client.get_blob_properties()

            def fetch(offset, length):
                return client.download_blob(
                    offset=offset, length=length, etag=properties.etag,
                    match_condition=MatchConditions.IfNotModified,
                    max_concurrency=1,
                ).readall()

            with RangeReader(properties.size, fetch, budget) as source:
                yield source, {
                    "source": f"azure://kubelmstorage01/{container}/{blob}",
                    "etag": properties.etag,
                    "last_modified": properties.last_modified.isoformat(),
                }
        finally:
            client.close()
