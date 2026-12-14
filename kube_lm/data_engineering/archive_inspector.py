"""List ZIP/TAR members and sample text without extracting files to disk."""

from collections import Counter
import gzip
import io
from pathlib import Path, PurePosixPath, PureWindowsPath
import tarfile
import zipfile

from sources import InspectionError, MIB


TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".json", ".jsonl", ".yaml", ".yml"}


class ExpandedReader(io.RawIOBase):
    """Limit decompressed bytes consumed while walking a streaming TAR."""

    def __init__(self, source, limit):
        self.source = source
        self.limit = limit
        self.consumed = 0

    def readable(self):
        return True

    def read(self, size=-1):
        size = self.limit - self.consumed + 1 if size < 0 else size
        data = self.source.read(min(size, self.limit - self.consumed + 1))
        self.consumed += len(data)
        if self.consumed > self.limit:
            raise InspectionError("Expanded TAR byte budget exhausted; inspection is incomplete")
        return data


def safe_member(name):
    normalized = name.replace("\\", "/")
    if (PurePosixPath(normalized).is_absolute()
            or PureWindowsPath(name).drive
            or ".." in PurePosixPath(normalized).parts):
        raise InspectionError(f"Unsafe archive member path: {name!r}")


def is_docs(name):
    return "content/en/docs/" in name.replace("\\", "/")


def is_license(name):
    return PurePosixPath(name).name.lower().startswith(("license", "copying", "notice"))


def is_text(name):
    return Path(name).suffix.lower() in TEXT_SUFFIXES or is_license(name)


def preview(data):
    text = data.decode("utf-8", errors="replace")
    return {"text": text, "replacement_characters": text.count("\ufffd")}


def inspect_zip(source, args):
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        if len(members) > args.max_members:
            raise InspectionError("ZIP member limit exceeded")
        files = []
        extensions = Counter()
        for member in members:
            safe_member(member.filename)
            mode = (member.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise InspectionError(f"ZIP symlink is not supported: {member.filename!r}")
            if not member.is_dir():
                files.append(member)
                extensions[Path(member.filename).suffix.lower() or "(none)"] += 1
        candidates = sorted(
            (member for member in files if is_text(member.filename)),
            key=lambda member: (
                not is_docs(member.filename),
                not is_license(member.filename),
                member.filename,
            ),
        )
        samples = []
        for member in candidates[:args.samples]:
            sample = {"path": member.filename, "size": member.file_size}
            if member.file_size > args.max_member_mib * MIB:
                sample["status"] = "not sampled: member exceeds size limit"
            else:
                with archive.open(member) as stream:
                    sample.update(preview(stream.read(args.sample_bytes)))
                sample["status"] = "prefix only; not a full CRC/integrity check"
            samples.append(sample)
        return {
            "format": "zip",
            "member_count": len(members),
            "file_count": len(files),
            "declared_uncompressed_bytes": sum(member.file_size for member in files),
            "english_docs_files": sum(is_docs(member.filename) for member in files),
            "extensions": dict(extensions),
            "first_paths": [member.filename for member in files[:20]],
            "license_paths": [member.filename for member in files if is_license(member.filename)],
            "samples": samples,
            "scope": "Complete directory listing; only selected file prefixes read",
        }


def inspect_tar(source, args, compressed):
    decoded = gzip.GzipFile(fileobj=source) if compressed else source
    expanded = ExpandedReader(decoded, args.max_expanded_mib * MIB)
    count = 0
    files = 0
    total_size = 0
    docs = 0
    paths = []
    licenses = []
    extensions = Counter()
    samples = []
    try:
        with tarfile.open(fileobj=expanded, mode="r|") as archive:
            for member in archive:
                count += 1
                if count > args.max_members:
                    raise InspectionError("TAR member limit exceeded")
                safe_member(member.name)
                if not (member.isfile() or member.isdir()):
                    raise InspectionError(f"Unsupported TAR member type: {member.name!r}")
                if not member.isfile():
                    continue
                files += 1
                total_size += member.size
                docs += is_docs(member.name)
                extensions[Path(member.name).suffix.lower() or "(none)"] += 1
                if len(paths) < 20:
                    paths.append(member.name)
                if is_license(member.name):
                    licenses.append(member.name)
                if is_text(member.name) and len(samples) < args.samples:
                    sample = {"path": member.name, "size": member.size}
                    if member.size > args.max_member_mib * MIB:
                        sample["status"] = "not sampled: member exceeds size limit"
                    else:
                        with archive.extractfile(member) as stream:
                            sample.update(preview(stream.read(args.sample_bytes)))
                        sample["status"] = "prefix only"
                    samples.append(sample)
    finally:
        if compressed:
            decoded.close()
    return {
        "format": "tar.gz" if compressed else "tar",
        "member_count": count,
        "file_count": files,
        "declared_uncompressed_bytes": total_size,
        "expanded_bytes_read": expanded.consumed,
        "english_docs_files": docs,
        "extensions": dict(extensions),
        "first_paths": paths,
        "license_paths": licenses,
        "samples": samples,
        "scope": "TAR traversal completed; not a full payload integrity check",
    }
