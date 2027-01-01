"""Convert the HTML of a documentation page to Markdown with the standard library."""

from __future__ import annotations

import re
from html.parser import HTMLParser

_SKIPPED = frozenset({"head", "nav", "noscript", "script", "style", "svg", "template"})
_BLOCKS = frozenset(
    "article aside blockquote body dd div dl dt fieldset figure footer form header html main "
    "p section table tbody thead".split()
)
_HEADINGS = {f"h{level}": "#" * level + " " for level in range(1, 7)}


class _MarkdownBuilder(HTMLParser):
    """Collects text. Whitespace is collapsed except inside ``pre``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skipped: list[str] = []
        self._lists: list[int | None] = []
        self._links: list[str] = []
        self._preformatted = 0

    def text(self) -> str:
        text = "".join(self._parts)
        # A blank line separates blocks. Code keeps its own line breaks.
        sections = re.split(r"(```\n.*?\n```)", text, flags=re.DOTALL)
        for index in range(0, len(sections), 2):
            section = re.sub(r"(?<![ \t])[ \t]*\n[ \t]*", "\n", sections[index])
            sections[index] = re.sub(r"\n{3,}", "\n\n", section)
        return "".join(sections).strip()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipped or tag in _SKIPPED:
            if tag in _SKIPPED:
                self._skipped.append(tag)
            return
        if tag in _HEADINGS:
            self._parts.append("\n\n" + _HEADINGS[tag])
        elif tag == "pre":
            self._preformatted += 1
            self._parts.append("\n\n```\n")
        elif tag == "code" and not self._preformatted:
            self._parts.append("`")
        elif tag == "a":
            self._links.append(dict(attrs).get("href") or "")
            self._parts.append("[")
        elif tag in ("ul", "ol"):
            self._parts.append("\n" if self._lists else "\n\n")
            self._lists.append(0 if tag == "ol" else None)
        elif tag == "li":
            marker = "- "
            if self._lists and self._lists[-1] is not None:
                self._lists[-1] += 1
                marker = f"{self._lists[-1]}. "
            self._parts.append("\n" + marker)
        elif tag == "br":
            self._parts.append("\n")
        elif tag == "tr":
            self._parts.append("\n|")
        elif tag in ("td", "th"):
            self._parts.append(" ")
        elif tag in _BLOCKS:
            self._parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skipped:
            if tag == self._skipped[-1]:
                self._skipped.pop()
            return
        if tag == "pre" and self._preformatted:
            self._preformatted -= 1
            self._parts.append("\n```\n\n")
        elif tag == "code" and not self._preformatted:
            self._parts.append("`")
        elif tag == "a" and self._links:
            self._parts.append(f"]({self._links.pop()})")
        elif tag in ("ul", "ol"):
            if self._lists:
                self._lists.pop()
            self._parts.append("\n" if self._lists else "\n\n")
        elif tag in ("td", "th"):
            self._parts.append(" |")
        elif tag in _HEADINGS or tag in _BLOCKS:
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skipped:
            return
        if self._preformatted:
            self._parts.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        if text == " " and (not self._parts or self._parts[-1].endswith(("\n", " ", "|"))):
            return
        self._parts.append(text)


def html_to_markdown(html: str) -> str:
    """Return the readable content of an HTML page as Markdown."""
    builder = _MarkdownBuilder()
    builder.feed(html)
    builder.close()
    return builder.text()
