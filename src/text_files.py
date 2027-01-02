"""Read text files in the Unicode encodings that editors and shells write."""

from __future__ import annotations

import codecs
import io
import os

# UTF-32 comes first, because its little-endian mark starts with the mark of UTF-16.
_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def read_text_file(
    path: str | os.PathLike[str], *, errors: str = "replace", newline: str | None = None
) -> str:
    """Return the text of a file without its byte order mark.

    The byte order mark selects UTF-8, UTF-16 or UTF-32. A file without one is read as UTF-8.

    Args:
        path: Path of the file
        errors: What to do with bytes that are not valid, as in ``open``
        newline: How to treat line endings, as in ``open``
    """
    with open(path, "rb") as stream:
        start = stream.read(4)
        stream.seek(0)
        encoding = next(
            (name for mark, name in _BYTE_ORDER_MARKS if start.startswith(mark)), "utf-8"
        )
        with io.TextIOWrapper(stream, encoding=encoding, errors=errors, newline=newline) as text:
            return text.read()


def without_byte_order_mark(text: str) -> str:
    """Return a text without the byte order mark that it kept when it was read as UTF-8."""
    return text.removeprefix("\ufeff")
