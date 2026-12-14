"""Select English documentation and resolve referenced examples inside the ZIP."""

from pathlib import PurePosixPath
import zipfile

from archive_inspector import safe_member
from convert_kubernetes_markdown_to_text import CleaningError, clean_markdown, split_front_matter
from normalize_deduplicate_and_split_text import Document
from sources import InspectionError


DOCS_MARKER = "content/en/docs/"
EXAMPLE_SUFFIXES = {".yaml", ".yml", ".json", ".sh", ".txt", ".conf"}


def read_member(archive, member, max_bytes):
    if member.file_size > max_bytes:
        raise CleaningError("document_exceeds_byte_limit")
    with archive.open(member) as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise CleaningError("document_exceeds_byte_limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CleaningError("invalid_utf8") from error


def iter_kubernetes(source, max_scan, max_document_bytes):
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) > 100000:
            raise InspectionError("ZIP exceeds the 100,000 member limit")
        members = {}
        for entry in entries:
            safe_member(entry.filename)
            if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise InspectionError(f"ZIP symlink is not supported: {entry.filename!r}")
            if entry.filename in members:
                raise InspectionError(f"Duplicate ZIP member: {entry.filename!r}")
            members[entry.filename] = entry
        candidates = sorted(
            name for name, entry in members.items()
            if not entry.is_dir() and DOCS_MARKER in name and name.endswith(".md")
        )
        roots = {name.split(DOCS_MARKER, 1)[0] for name in candidates}
        if len(roots) != 1:
            raise InspectionError("Expected one English documentation tree in the ZIP")
        root = roots.pop()
        for name in candidates[:max_scan]:
            relative = name[len(root + DOCS_MARKER):]
            route = relative.removesuffix(".md").removesuffix("_index")
            metadata = {
                "path": name,
                "url": "https://kubernetes.io/docs/" + route.rstrip("/") + "/",
                "examples": [],
                "glossary_paths": [],
            }
            referenced_bytes = 0

            def read_reference(member_path):
                nonlocal referenced_bytes
                if member_path not in members or members[member_path].is_dir():
                    raise CleaningError(f"missing_reference:{member_path}")
                referenced_bytes += members[member_path].file_size
                if referenced_bytes > max_document_bytes:
                    raise CleaningError("combined_references_exceed_byte_limit")
                return read_member(archive, members[member_path], max_document_bytes)

            def load_example(path):
                safe_member(path)
                if PurePosixPath(path).suffix not in EXAMPLE_SUFFIXES:
                    raise CleaningError(f"unsupported_example_type:{path}")
                member_path = root + "content/en/examples/" + path
                if member_path not in members or members[member_path].is_dir():
                    raise CleaningError(f"missing_example:{path}")
                text = read_reference(member_path)
                metadata["examples"].append(member_path)
                language = {".yml": "yaml", ".sh": "shell"}.get(
                    PurePosixPath(path).suffix, PurePosixPath(path).suffix[1:],
                )
                return text, language

            def load_glossary(term):
                safe_member(term)
                if "/" in term or "\\" in term:
                    raise CleaningError("invalid_glossary_term")
                member_path = root + DOCS_MARKER + "reference/glossary/" + term + ".md"
                fields, body = split_front_matter(read_reference(member_path))
                title = fields.get("title")
                if not isinstance(title, str) or not title:
                    raise CleaningError(f"missing_glossary_title:{term}")
                if member_path not in metadata["glossary_paths"]:
                    metadata["glossary_paths"].append(member_path)
                return title, body

            try:
                raw = read_member(archive, members[name], max_document_bytes)
                text, title = clean_markdown(raw, load_example, load_glossary)
                if len(text.encode("utf-8")) > max_document_bytes:
                    raise CleaningError("expanded_document_exceeds_byte_limit")
                metadata["title"] = title
                yield Document(text, metadata)
            except CleaningError as error:
                yield Document(None, metadata, str(error))
