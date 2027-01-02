"""Compile stored memories into Markdown articles and an index.

Each category becomes one article. Memories with the same statement are included once, and articles
with similar words link to each other.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .account_registry import full_scope, scope_directory
from .data_dir import data_path
from .memory_api import MemoryAPI

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_MAX_FILE_NAME_CHARACTERS = 60  # A character can need four bytes, and file systems allow 255.


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in _WORD_RE.findall(text)}


def _normalize(text: str) -> str:
    """Return the text without differences in case, spacing and final punctuation.

    All words are kept, because each can change the meaning.
    """
    return " ".join(text.casefold().split()).rstrip(" .!?;。！？")


def _file_name(title: str, used: set[str]) -> str:
    """Return a file name for an article that is not in ``used``, and add it.

    A category is free text, so all characters except letters, digits and underscores are replaced.
    """
    base = re.sub(r"\W+", "-", title.lower()).strip("-")[:_MAX_FILE_NAME_CHARACTERS] or "article"
    name, number = f"{base}.md", 2
    while name in used:
        name, number = f"{base}-{number}.md", number + 1
    used.add(name)
    return name


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class ConceptArticle:
    """The memories of one category. ``related`` maps file names of articles to their titles."""

    title: str
    category: str
    memories: list[dict[str, Any]] = field(default_factory=list)
    file_name: str = ""
    related: dict[str, str] = field(default_factory=dict)

    @property
    def related_titles(self) -> list[str]:
        return list(self.related.values())

    def to_markdown(self) -> str:
        lines = [f"# {self.title}\n"]
        lines.append(f"**Category:** {self.category}  ")
        lines.append(f"**Entries:** {len(self.memories)}  ")
        lines.append(f"**Compiled:** {_utc_now_iso()}\n")

        for mem in self.memories:
            confidence = mem.get("confidence", "")
            conf_str = f" (confidence: {confidence})" if confidence else ""
            lines.append(f"- {mem['text']}{conf_str}")

        if self.related:
            lines.append("\n## Related concepts\n")
            for file_name, title in self.related.items():
                lines.append(f"- [{title}]({file_name})")

        lines.append("")
        return "\n".join(lines)


@dataclass
class CompilationResult:
    """Result of a compilation. ``deduplicated`` is the number of repeated memories."""

    articles: list[ConceptArticle] = field(default_factory=list)
    index_markdown: str = ""
    total_memories: int = 0
    deduplicated: int = 0
    output_dir: str = ""


class KnowledgeCompiler:
    """Group memories by category, remove repeated statements and create the articles."""

    def __init__(
        self,
        *,
        output_dir: Path | str | None = None,
    ):
        self._output_dir = (
            Path(output_dir) if output_dir else scope_directory(data_path("compiled"), full_scope())
        )

    def compile(
        self,
        memories: list[dict[str, Any]],
        *,
        write_files: bool = False,
    ) -> CompilationResult:
        """Create one article for each category and an index.

        Args:
            memories: Dictionaries from ``MemoryAPI.list_memories``
            write_files: Write the articles and ``index.md`` to the output directory
        """
        total = len(memories)

        deduped = self._deduplicate(memories)

        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for mem in deduped:
            groups[mem.get("category") or "general"].append(mem)

        articles: list[ConceptArticle] = []
        used_names = {"index.md"}
        for category, mems in sorted(groups.items()):
            title = category.replace("_", " ").title()
            articles.append(
                ConceptArticle(
                    title=title,
                    category=category,
                    memories=mems,
                    file_name=_file_name(title, used_names),
                )
            )

        self._cross_link(articles)

        index_md = self._build_index(articles)

        result = CompilationResult(
            articles=articles,
            index_markdown=index_md,
            total_memories=total,
            deduplicated=total - len(deduped),
            output_dir=str(self._output_dir),
        )

        if write_files:
            self._write(articles, index_md)

        return result

    def compile_from_api(
        self,
        *,
        memory_api: MemoryAPI | None = None,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        write_files: bool = False,
    ) -> CompilationResult:
        """Compile the memories of a scope. Without ``memory_api`` the shared instance is used."""
        api = memory_api or MemoryAPI.get_api()
        memories = api.list_memories(
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        return self.compile(memories, write_files=write_files)

    def _deduplicate(self, memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep the first of several memories that make the same statement."""
        kept: dict[str, dict[str, Any]] = {}
        for mem in memories:
            kept.setdefault(_normalize(str(mem.get("text", ""))), mem)
        return list(kept.values())

    def _cross_link(self, articles: list[ConceptArticle]) -> None:
        """Link two articles if more than 10 percent of their combined words occur in both."""
        article_tokens: list[set[str]] = []
        for article in articles:
            combined = " ".join(m.get("text", "") for m in article.memories)
            article_tokens.append(_tokenize(combined))

        for i, article in enumerate(articles):
            for j, other in enumerate(articles):
                if i == j:
                    continue
                overlap = len(article_tokens[i] & article_tokens[j])
                union = len(article_tokens[i] | article_tokens[j])
                if union > 0 and overlap / union > 0.1:
                    article.related[other.file_name] = other.title

    def _build_index(self, articles: list[ConceptArticle]) -> str:
        """Return the Markdown index with a link to each article."""
        lines = ["# Knowledge Index\n"]
        lines.append(f"**Compiled:** {_utc_now_iso()}  ")
        lines.append(f"**Articles:** {len(articles)}\n")
        for article in articles:
            count = len(article.memories)
            lines.append(
                f"- [{article.title}]({article.file_name}) — {count} entries ({article.category})"
            )
        lines.append("")
        return "\n".join(lines)

    def _write(self, articles: list[ConceptArticle], index_md: str) -> None:
        """Write the articles and the index as Markdown files."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        for article in articles:
            path = self._output_dir / article.file_name
            path.write_text(article.to_markdown(), encoding="utf-8", newline="\n")
        index_path = self._output_dir / "index.md"
        index_path.write_text(index_md, encoding="utf-8", newline="\n")
