"""Remove page settings and expand supported Kubernetes tags, leaving code intact."""

import re
import shlex

import yaml


SHORTCODE = re.compile(r"{{(?:<\s*(.*?)\s*>|%\s*(.*?)\s*%)}}", re.DOTALL)
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
WRAPPERS = {"note", "warning", "caution", "details", "tabs", "tab", "capture"}


class CleaningError(ValueError):
    """A document cannot be rendered safely by this sample cleaner."""


def split_front_matter(text):
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not text.startswith("---\n"):
        return {}, text
    match = re.search(r"^---[ \t]*$", text[4:], flags=re.MULTILINE)
    if not match:
        raise CleaningError("unterminated_front_matter")
    try:
        metadata = yaml.safe_load(text[4:4 + match.start()])
    except yaml.YAMLError as error:
        raise CleaningError("invalid_front_matter") from error
    if not isinstance(metadata, dict):
        raise CleaningError("front_matter_is_not_a_mapping")
    return metadata, text[4 + match.end():].lstrip("\n")


def code_block(text, language):
    runs = re.findall(r"`+", text)
    fence = "`" * max(3, max((len(run) + 1 for run in runs), default=3))
    return f"\n\n{fence}{language}\n{text.rstrip()}\n{fence}\n\n"


def render_shortcode(match, load_example, load_glossary, depth):
    try:
        parts = shlex.split(match.group(1) if match.group(1) is not None else match.group(2))
    except ValueError as error:
        raise CleaningError("invalid_shortcode_arguments") from error
    if not parts:
        raise CleaningError("empty_shortcode")
    name = parts[0]
    attrs = dict(part.split("=", 1) for part in parts[1:] if "=" in part)
    if name.startswith("/") and name[1:] in WRAPPERS:
        return "\n\n"
    if name in WRAPPERS:
        label = attrs.get("summary") or attrs.get("name")
        if name in {"note", "warning", "caution"}:
            label = name.capitalize()
        return f"\n\n{label}:\n\n" if label else "\n\n"
    if name == "glossary_tooltip" and attrs.get("text"):
        return attrs["text"]
    if name in {"glossary_tooltip", "glossary_definition"} and attrs.get("term_id"):
        if load_glossary is None:
            raise CleaningError("glossary_loader_not_available")
        title, body = load_glossary(attrs["term_id"])
        if name == "glossary_tooltip":
            return title
        length = attrs.get("length")
        if length not in {"short", "long", "all"}:
            raise CleaningError("unsupported_glossary_length")
        definition, _ = clean_markdown(body, load_example, load_glossary, depth + 1)
        if length == "short":
            definition = definition.split("\n\n", 1)[0]
        if not definition:
            raise CleaningError("empty_glossary_definition")
        if attrs.get("prepend"):
            definition = attrs["prepend"] + " " + definition[0].lower() + definition[1:]
        return definition
    if name == "heading" and parts[1:] == ["whatsnext"]:
        return "\n\n## What's next\n\n"
    if name == "feature-state":
        label = " ".join(
            value for value in (attrs.get("for_k8s_version"), attrs.get("state")) if value
        )
        return f"\n\nFeature state: {label}.\n\n" if label else ""
    if name == "figure" and attrs.get("alt"):
        return f"\n\n[Diagram: {attrs['alt']}]\n\n"
    if name in {"code", "codenew"} and attrs.get("file"):
        text, language = load_example(attrs["file"])
        return code_block(text, language)
    raise CleaningError(f"unsupported_shortcode:{name}")


def clean_prose(text, load_example, load_glossary, depth):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    if "<!--" in text:
        raise CleaningError("unterminated_html_comment")
    # Check the source prose, not generated code blocks returned by shortcodes.
    without_shortcodes = SHORTCODE.sub("", text)
    if re.search(r"</?[A-Za-z][^>]*>", without_shortcodes):
        raise CleaningError("unsupported_html")
    if "{{" in without_shortcodes or "}}" in without_shortcodes:
        raise CleaningError("unsupported_template_expression")
    text = SHORTCODE.sub(
        lambda match: render_shortcode(match, load_example, load_glossary, depth), text,
    )
    text = re.sub(r"(?m)^(#{1,6}\s+.*?)\s+\{#[^}]+\}\s*$", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def clean_markdown(raw, load_example, load_glossary=None, depth=0):
    if depth > 4:
        raise CleaningError("glossary_recursion_limit")
    metadata, body = split_front_matter(raw)
    output = []
    prose = []
    fence = None
    for line in body.splitlines(keepends=True):
        match = FENCE.match(line)
        if fence:
            output.append(line)
            if (match and match.group(1)[0] == fence[0]
                    and len(match.group(1)) >= len(fence)
                    and not match.group(2).strip()):
                fence = None
        elif match:
            output.append(clean_prose("".join(prose), load_example, load_glossary, depth))
            prose.clear()
            output.append(line)
            fence = match.group(1)
        else:
            prose.append(line)
    if fence:
        raise CleaningError("unterminated_code_fence")
    output.append(clean_prose("".join(prose), load_example, load_glossary, depth))
    text = "".join(output).strip()
    title = metadata.get("title")
    if title is not None and not isinstance(title, str):
        raise CleaningError("title_is_not_text")
    if text and title:
        text = f"# {title}\n\n{text}"
    return text, title
