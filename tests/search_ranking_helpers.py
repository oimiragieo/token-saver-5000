"""Shared helpers for setting the search ranking in all modules that import it."""

from __future__ import annotations


def current_search_ranking() -> tuple[str, str, str]:
    import src.constants as _constants
    import src.semantic_compressor as _sc
    import src.handlers.compression_handlers as _ch

    return (_constants.SEARCH_RANKING, _sc.SEARCH_RANKING, _ch.SEARCH_RANKING)


def set_search_ranking(path: str) -> tuple[str, str, str]:
    import src.constants as _constants
    import src.semantic_compressor as _sc
    import src.handlers.compression_handlers as _ch

    orig = current_search_ranking()
    normalized = path.lower().strip()
    _constants.SEARCH_RANKING = normalized
    _sc.SEARCH_RANKING = normalized
    _ch.SEARCH_RANKING = normalized
    return orig


def restore_search_ranking(orig: tuple[str, str, str]) -> None:
    import src.constants as _constants
    import src.semantic_compressor as _sc
    import src.handlers.compression_handlers as _ch

    _constants.SEARCH_RANKING, _sc.SEARCH_RANKING, _ch.SEARCH_RANKING = orig
