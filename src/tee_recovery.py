"""Store of original output, so that text removed by compression can be recovered.

The store keeps the most recent entries within a limit for their number and size. With a
directory, each entry is also a file, which several processes can share. Secrets are
redacted in the files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .atomic_io import read_json, write_json
from .redaction import redact_secrets

_TOKEN_ESTIMATOR: Any = None


def _get_token_estimator() -> Any:
    global _TOKEN_ESTIMATOR
    if _TOKEN_ESTIMATOR is None:
        from .token_estimation import TokenEstimator

        _TOKEN_ESTIMATOR = TokenEstimator()
    return _TOKEN_ESTIMATOR


_LEGACY_SCOPES = frozenset({"default", "__global__"})

_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

_SENSITIVE_FIELD_NAMES = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "private_key",
    "authorization",
    "auth",
)


def _validate_entry_id(entry_id: str) -> str:
    """Return the ID, or raise ValueError if it cannot safely be part of a file name."""
    if not isinstance(entry_id, str) or not _ENTRY_ID_RE.fullmatch(entry_id):
        raise ValueError(
            f"Invalid entry_id {entry_id!r}. Use the ID that was returned with the output."
        )
    return entry_id


def _is_sensitive_key(key: Any) -> bool:
    """Return whether a key contains the name of a secret, such as ``api_key``."""
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower().replace("-", "_").replace(" ", "_")
    return any(term in normalized for term in _SENSITIVE_FIELD_NAMES)


def _redact_value(value: Any, redactor: Callable[[str], str]) -> tuple[Any, bool]:
    """Return the value without secrets and whether anything was removed.

    Dictionaries, lists and tuples are processed recursively. A tuple becomes a list.
    """
    if isinstance(value, str):
        redacted = redactor(value)
        return redacted, redacted != value
    if isinstance(value, dict):
        out_dict: Dict[Any, Any] = {}
        changed = False
        for k, v in value.items():
            rk, ck = _redact_value(k, redactor)
            if _is_sensitive_key(k):
                rv = "[REDACTED_SECRET]"
                cv = v != "[REDACTED_SECRET]"
            else:
                rv, cv = _redact_value(v, redactor)
            out_dict[rk] = rv
            changed = changed or ck or cv
        return out_dict, changed
    if isinstance(value, list):
        out_list: List[Any] = []
        changed = False
        for item in value:
            ri, ci = _redact_value(item, redactor)
            out_list.append(ri)
            changed = changed or ci
        return out_list, changed
    if isinstance(value, tuple):
        out_items: List[Any] = []
        changed = False
        for item in value:
            ri, ci = _redact_value(item, redactor)
            out_items.append(ri)
            changed = changed or ci
        return out_items, changed
    return value, False


@dataclass
class TeeEntry:
    """A saved original with its compressed text and its scope."""

    entry_id: str
    original_text: str
    compressed_text: str
    compression_pct: float
    source: str  # Component that saved the entry, such as "cli_optimizer"
    command_hint: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    estimated_tokens: int = 0
    visible: bool = True
    workspace_id: str = "default"
    session_id: str = "default"
    redacted_on_disk: bool = False

    def __post_init__(self) -> None:
        if self.estimated_tokens == 0 and self.original_text:
            self.estimated_tokens = _get_token_estimator().count_tokens(self.original_text)

    @property
    def size_bytes(self) -> int:
        return len(self.original_text.encode("utf-8"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "compression_pct": round(self.compression_pct, 1),
            "source": self.source,
            "command_hint": self.command_hint,
            "timestamp": self.timestamp,
            "size_bytes": self.size_bytes,
            "original_length": len(self.original_text),
            "compressed_length": len(self.compressed_text),
            "estimated_tokens": self.estimated_tokens,
            "visible": self.visible,
            "workspace_id": self.workspace_id,
            "session_id": self.session_id,
            "redacted_on_disk": self.redacted_on_disk,
            "metadata": self.metadata,
        }


# Values of TEE_MODE, which selects the originals that are saved.
TEE_MODE_FAILURES = "failures"  # Originals of which a large part was removed
TEE_MODE_ALWAYS = "always"  # All originals
TEE_MODE_NEVER = "never"  # No originals

# In the mode "failures", an original is saved if at least this percentage was removed.
DEFAULT_COMPRESSION_THRESHOLD = 80.0

# Limits for the saved originals. The oldest ones are removed first.
DEFAULT_MAX_ENTRIES = 50
DEFAULT_MAX_SIZE_MB = 100.0


class TeeStore:
    """Keep original output in memory and, with ``persist_dir``, in files."""

    def __init__(
        self,
        mode: str = TEE_MODE_FAILURES,
        compression_threshold: float = DEFAULT_COMPRESSION_THRESHOLD,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_size_mb: float = DEFAULT_MAX_SIZE_MB,
        persist_dir: Optional[str] = None,
        redactor: Optional[Callable[[str], str]] = None,
    ):
        """Create a store.

        Args:
            mode: "failures", "always" or "never"
            compression_threshold: Percentage that must be removed in the mode "failures"
            max_entries: Maximum number of entries
            max_size_mb: Maximum total size of the original texts
            persist_dir: Directory for the files, or None to keep the entries in memory only
            redactor: Function that removes secrets from a text before it is written to a file
        """
        self.mode = mode
        self.compression_threshold = compression_threshold
        self.max_entries = max_entries
        self.max_size_bytes = int(max_size_mb * 1024 * 1024)
        self.persist_dir = persist_dir
        self._redactor = redactor or redact_secrets

        self._entries: Dict[str, TeeEntry] = {}  # Oldest first.

        if persist_dir:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_id(
        text: str,
        source: str,
        workspace_id: str = "default",
        session_id: str = "default",
    ) -> str:
        """Return an ID of 12 hexadecimal digits that depends on the text, the source and the scope."""
        payload = json.dumps([workspace_id, session_id, source, text], ensure_ascii=False)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        return digest

    def should_tee(self, compression_pct: float) -> bool:
        """Return whether to save the original of an output of which this percentage was removed."""
        if self.mode == TEE_MODE_NEVER:
            return False
        if self.mode == TEE_MODE_ALWAYS:
            return True
        return compression_pct >= self.compression_threshold

    def store(
        self,
        original_text: str,
        compressed_text: str,
        compression_pct: float,
        source: str,
        command_hint: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        workspace_id: str = "default",
        session_id: str = "default",
        visible: bool = True,
    ) -> Optional[str]:
        """Save an original and return its ID, or return None if ``should_tee`` is False."""
        if not self.should_tee(compression_pct):
            return None

        entry_id = self.generate_id(
            original_text,
            source,
            workspace_id=workspace_id,
            session_id=session_id,
        )
        entry = TeeEntry(
            entry_id=entry_id,
            original_text=original_text,
            compressed_text=compressed_text,
            compression_pct=compression_pct,
            source=source,
            command_hint=command_hint,
            metadata=metadata or {},
            visible=visible,
            workspace_id=workspace_id,
            session_id=session_id,
        )

        self._persist_entry(entry)
        self._sync()
        self._entries.pop(entry_id, None)
        self._entries[entry_id] = entry
        self._evict()

        return entry_id

    def __contains__(self, entry_id: object) -> bool:
        return entry_id in self._entries

    @staticmethod
    def _entry_matches_scope(
        entry: TeeEntry,
        workspace_id: Optional[str],
        session_id: Optional[str],
    ) -> bool:
        ws_ok = (
            entry.workspace_id in _LEGACY_SCOPES
            if workspace_id is None
            else entry.workspace_id == workspace_id
        )
        sess_ok = (
            entry.session_id in _LEGACY_SCOPES
            if session_id is None
            else entry.session_id == session_id
        )
        return ws_ok and sess_ok

    @staticmethod
    def _check_scope(
        entry: TeeEntry,
        workspace_id: Optional[str],
        session_id: Optional[str],
    ) -> None:
        """Raise PermissionError if the entry belongs to another workspace or session."""
        if workspace_id is None:
            if entry.workspace_id not in _LEGACY_SCOPES:
                raise PermissionError(
                    f"Pass the workspace_id of saved original '{entry.entry_id}'."
                )
        elif entry.workspace_id != workspace_id:
            raise PermissionError(
                f"Saved original '{entry.entry_id}' belongs to another workspace_id."
            )

        if session_id is None:
            if entry.session_id not in _LEGACY_SCOPES:
                raise PermissionError(f"Pass the session_id of saved original '{entry.entry_id}'.")
        elif entry.session_id != session_id:
            raise PermissionError(
                f"Saved original '{entry.entry_id}' belongs to another session_id."
            )

    def _entry_path(self, entry_id: str) -> Path:
        """Return the path of the file for an entry, which must be inside ``persist_dir``."""
        _validate_entry_id(entry_id)
        if not self.persist_dir:
            raise ValueError("The store has no persist_dir, so entries have no files.")
        tee_dir = Path(self.persist_dir).resolve()
        path = (tee_dir / f"{entry_id}.json").resolve()
        if not path.is_relative_to(tee_dir):
            raise ValueError(f"The file of entry {entry_id!r} is outside persist_dir.")
        return path

    def get(
        self,
        entry_id: str,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[TeeEntry]:
        """Return an entry, or None if it does not exist.

        Raises:
            ValueError: If the ID is not valid
            PermissionError: If the entry belongs to another workspace or session
        """
        _validate_entry_id(entry_id)
        self._sync()
        entry = self._entries.get(entry_id)
        if entry is not None:
            self._check_scope(entry, workspace_id, session_id)
        return entry

    def get_original(
        self,
        entry_id: str,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return the original text of an entry, or None. The errors are those of ``get``."""
        entry = self.get(entry_id, workspace_id=workspace_id, session_id=session_id)
        return entry.original_text if entry else None

    def set_visibility(
        self,
        entry_id: str,
        visible: bool,
        workspace_id: str = "default",
        session_id: str = "default",
    ) -> TeeEntry:
        """Set the field ``visible`` of an entry and return the entry.

        Raises:
            KeyError: If the entry does not exist
            PermissionError: If the entry belongs to another workspace or session
        """
        entry = self.get(entry_id, workspace_id=workspace_id, session_id=session_id)
        if entry is None:
            raise KeyError(f"No saved original found with id '{entry_id}'")
        prev_visible = entry.visible
        entry.visible = visible
        if self.persist_dir:
            try:
                self._persist_entry(entry)
            except Exception:
                entry.visible = prev_visible
                raise
        return entry

    def list_entries(
        self,
        limit: int = 20,
        source: Optional[str] = None,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return the entries of a workspace and session without their texts, newest first.

        Without an ID, only entries that were saved without one are returned.
        """
        self._sync()
        entries: List[Dict[str, Any]] = []
        for entry in reversed(self._entries.values()):
            if not self._entry_matches_scope(entry, workspace_id, session_id):
                continue
            if source and entry.source != source:
                continue
            entries.append(entry.to_dict())
            if len(entries) >= limit:
                break
        return entries

    def delete(
        self,
        entry_id: str,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """Delete an entry and return whether it existed. The errors are those of ``get``."""
        if self.get(entry_id, workspace_id=workspace_id, session_id=session_id) is None:
            return False
        self._remove(entry_id)
        return True

    def clear(
        self,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> int:
        """Delete all entries of a workspace and session and return their number."""
        self._sync()
        to_remove = [
            entry_id
            for entry_id, entry in self._entries.items()
            if self._entry_matches_scope(entry, workspace_id, session_id)
        ]
        for entry_id in to_remove:
            self._remove(entry_id)
        return len(to_remove)

    @property
    def total_size_bytes(self) -> int:
        return sum(e.size_bytes for e in self._entries.values())

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def stats(
        self,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return the limits of the store and the statistics of a workspace and session."""
        self._sync()
        scoped_entries = [
            entry
            for entry in self._entries.values()
            if self._entry_matches_scope(entry, workspace_id, session_id)
        ]
        return {
            "mode": self.mode,
            "entry_count": len(scoped_entries),
            "max_entries": self.max_entries,
            "total_size_bytes": sum(e.size_bytes for e in scoped_entries),
            "max_size_bytes": self.max_size_bytes,
            "compression_threshold": self.compression_threshold,
            "oldest_entry": scoped_entries[0].timestamp if scoped_entries else None,
            "newest_entry": scoped_entries[-1].timestamp if scoped_entries else None,
        }

    def get_stats(
        self,
        workspace_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return the same result as ``stats``."""
        return self.stats(workspace_id=workspace_id, session_id=session_id)

    def _sync(self) -> None:
        """Make the entries match the files, which other processes can add and delete."""
        if not self.persist_dir:
            return
        present = {
            path.stem
            for path in Path(self.persist_dir).glob("*.json")
            if _ENTRY_ID_RE.fullmatch(path.stem)
        }
        entries = [entry for entry_id, entry in self._entries.items() if entry_id in present]
        loaded = (self._load_entry(entry_id) for entry_id in present - self._entries.keys())
        entries += [entry for entry in loaded if entry is not None]
        entries.sort(key=lambda entry: entry.timestamp)
        self._entries = {entry.entry_id: entry for entry in entries}

    def _remove(self, entry_id: str) -> None:
        if self.persist_dir:
            self._entry_path(entry_id).unlink(missing_ok=True)
        self._entries.pop(entry_id, None)

    def _evict(self) -> None:
        """Remove the oldest entries until the number and size are within their limits."""
        size = self.total_size_bytes
        for entry_id, entry in list(self._entries.items()):
            if len(self._entries) <= self.max_entries and size <= self.max_size_bytes:
                break
            size -= entry.size_bytes
            self._remove(entry_id)

    def _persist_entry(self, entry: TeeEntry) -> None:
        """Remove the secrets from an entry and write it to its JSON file."""
        if not self.persist_dir:
            return
        path = self._entry_path(entry.entry_id)
        r_orig, c1 = _redact_value(entry.original_text, self._redactor)
        r_comp, c2 = _redact_value(entry.compressed_text, self._redactor)
        r_src, c3 = _redact_value(entry.source, self._redactor)
        r_hint, c4 = _redact_value(entry.command_hint, self._redactor)
        r_ws, c5 = _redact_value(entry.workspace_id, self._redactor)
        r_sess, c6 = _redact_value(entry.session_id, self._redactor)
        r_meta, c7 = _redact_value(entry.metadata, self._redactor)
        redacted_on_disk = bool(entry.redacted_on_disk or c1 or c2 or c3 or c4 or c5 or c6 or c7)
        data = {
            "entry_id": entry.entry_id,
            "original_text": r_orig,
            "compressed_text": r_comp,
            "compression_pct": entry.compression_pct,
            "source": r_src,
            "command_hint": r_hint,
            "timestamp": entry.timestamp,
            "estimated_tokens": entry.estimated_tokens,
            "visible": entry.visible,
            "workspace_id": r_ws,
            "session_id": r_sess,
            "redacted_on_disk": redacted_on_disk,
            "metadata": r_meta,
        }
        write_json(path, data, ensure_ascii=False)

    def _load_entry(self, entry_id: str) -> Optional[TeeEntry]:
        """Return the entry from its file, or None if the file is missing or not valid."""
        if not self.persist_dir:
            return None
        try:
            data = read_json(self._entry_path(entry_id))
            return TeeEntry(
                entry_id=entry_id,
                original_text=data["original_text"],
                compressed_text=data["compressed_text"],
                compression_pct=data["compression_pct"],
                source=data["source"],
                command_hint=data.get("command_hint", ""),
                timestamp=data.get("timestamp", 0.0),
                metadata=data.get("metadata", {}),
                estimated_tokens=data.get("estimated_tokens", 0),
                visible=data.get("visible", True),
                workspace_id=data.get("workspace_id", "default"),
                session_id=data.get("session_id", "default"),
                redacted_on_disk=bool(data.get("redacted_on_disk", False)),
            )
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return None


def get_default_tee_dir() -> str:
    """Return the directory of the files. Each account of the HTTP server has its own."""
    from .account_registry import account_digest, registry_account
    from .data_dir import data_path

    base = str(data_path("tee"))
    owner = registry_account.get()
    if owner is None:
        return base
    return os.path.join(base, "accounts", account_digest(owner))


def create_tee_store(
    mode: Optional[str] = None,
    persist: bool = True,
) -> TeeStore:
    """Create a store with the settings of the ``TEE_*`` environment variables.

    Args:
        mode: Mode that replaces ``TEE_MODE``
        persist: Whether to write the entries to files in the default directory
    """
    resolved_mode = mode or os.getenv("TEE_MODE", TEE_MODE_FAILURES)
    threshold = float(os.getenv("TEE_COMPRESSION_THRESHOLD", str(DEFAULT_COMPRESSION_THRESHOLD)))
    max_entries = int(os.getenv("TEE_MAX_ENTRIES", str(DEFAULT_MAX_ENTRIES)))
    max_size_mb = float(os.getenv("TEE_MAX_SIZE_MB", str(DEFAULT_MAX_SIZE_MB)))

    persist_dir = get_default_tee_dir() if persist else None

    return TeeStore(
        mode=resolved_mode,
        compression_threshold=threshold,
        max_entries=max_entries,
        max_size_mb=max_size_mb,
        persist_dir=persist_dir,
    )
