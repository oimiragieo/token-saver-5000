"""In-memory registry of handoff bundles.

A handoff bundle contains what another agent needs to continue the work with a document. Each
bundle belongs to the workspace, user, agent and session of its document.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import sys
from datetime import datetime, timezone

if sys.version_info >= (3, 11):
    from datetime import UTC
else:
    UTC = timezone.utc
from threading import RLock
from typing import Any
from uuid import uuid4

from .account_registry import AccountObjects
from .bounded_registry import BoundedDict
from .constants import MAX_HANDOFF_BUNDLES
from .evidence_bundle import EvidenceBundle
from .identity_scope import display_file_id, scope_matches
from .toon_serializer import TOONSerializer


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass
class HandoffBundleRecord:
    """Content of a handoff bundle, its document and the audit summary of its evidence."""

    bundle_id: str
    scoped_doc_id: str
    created_at: str
    updated_at: str
    replay_text: str
    artifact: dict[str, Any]
    artifact_toon: str
    audit: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_artifact: bool = True) -> dict[str, Any]:
        """Return the record as a dictionary, with or without the content of the bundle."""
        payload = {
            "bundle_id": self.bundle_id,
            "doc_id": display_file_id(self.scoped_doc_id),
            "scoped_doc_id": self.scoped_doc_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "audit": deepcopy(self.audit),
            "metadata": deepcopy(self.metadata),
        }
        if include_artifact:
            payload["artifact"] = deepcopy(self.artifact)
            payload["artifact_toon"] = self.artifact_toon
            payload["replay_text"] = self.replay_text
        return payload


class HandoffBundleRegistry:
    """Registry of handoff bundles.

    Above ``max_bundles``, a new bundle replaces the oldest one. The bundles are lost when the
    server stops.
    """

    _instances: AccountObjects[HandoffBundleRegistry]

    def __init__(self, max_bundles: int = MAX_HANDOFF_BUNDLES):
        self._lock = RLock()
        self._bundles: dict[str, HandoffBundleRecord] = BoundedDict(max_bundles)
        self._serializer = TOONSerializer()

    @classmethod
    def get_registry(cls) -> HandoffBundleRegistry:
        """Return the registry of the current account, and create it on the first call."""
        return cls._instances.get()

    @classmethod
    def reset_singleton(cls) -> None:
        """Discard the registries of all accounts. ``get_registry`` then creates new ones."""
        cls._instances.clear()

    def create_bundle(
        self,
        *,
        scoped_doc_id: str,
        artifact: dict[str, Any],
        replay_text: str,
        evidence_bundle: EvidenceBundle,
        metadata: dict[str, Any] | None = None,
        bundle_id: str | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Store a bundle and return it. The same ``bundle_id`` replaces a bundle of the document.

        Raises:
            ValueError: If ``bundle_id`` belongs to another document
        """
        with self._lock:
            resolved_bundle_id = bundle_id or str(uuid4())
            existing = self._bundles.get(resolved_bundle_id)
            if existing is not None and existing.scoped_doc_id != scoped_doc_id:
                raise ValueError(
                    f"bundle_id '{resolved_bundle_id}' is already in use. Choose another one."
                )
            timestamp = created_at or _utc_now()
            artifact_payload = deepcopy(artifact)
            artifact_payload["bundle_id"] = resolved_bundle_id
            artifact_payload.setdefault("doc_id", display_file_id(scoped_doc_id))
            artifact_payload.setdefault("scoped_doc_id", scoped_doc_id)
            artifact_payload.setdefault("created_at", timestamp)
            artifact_toon = self._serializer.serialize_handoff_bundle(artifact_payload)

            record = HandoffBundleRecord(
                bundle_id=resolved_bundle_id,
                scoped_doc_id=scoped_doc_id,
                created_at=timestamp,
                updated_at=timestamp,
                replay_text=replay_text,
                artifact=artifact_payload,
                artifact_toon=artifact_toon,
                audit=evidence_bundle.audit_summary(),
                metadata=deepcopy(metadata or {}),
            )
            self._bundles[resolved_bundle_id] = record
            return record.to_dict(include_artifact=True)

    def forget_document(self, scoped_doc_id: str) -> int:
        """Delete the bundles of a document and return their number."""
        with self._lock:
            bundle_ids = [
                bundle_id
                for bundle_id, record in self._bundles.items()
                if record.scoped_doc_id == scoped_doc_id
            ]
            for bundle_id in bundle_ids:
                del self._bundles[bundle_id]
            return len(bundle_ids)

    def list_bundles(
        self,
        *,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        file_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the bundles in the scope of the caller without their content, newest first."""
        with self._lock:
            results: list[dict[str, Any]] = []
            for record in sorted(
                self._bundles.values(), key=lambda item: item.created_at, reverse=True
            ):
                if not scope_matches(
                    record.scoped_doc_id,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    session_id=session_id,
                ):
                    continue
                if file_id and display_file_id(record.scoped_doc_id) != file_id:
                    continue
                results.append(record.to_dict(include_artifact=False))
            return results

    def get_bundle(
        self,
        bundle_id: str,
        *,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Return a bundle with its content.

        Raises:
            ValueError: If the bundle does not exist in the scope of the caller
        """
        with self._lock:
            record = self._bundles.get(bundle_id)
            if record is None or not scope_matches(
                record.scoped_doc_id,
                workspace_id=workspace_id,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
            ):
                raise ValueError(f"Handoff bundle '{bundle_id}' not found")
            return record.to_dict(include_artifact=True)

    def replay_bundle(
        self,
        bundle_id: str,
        *,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the content of a bundle without its metadata and timestamps.

        Raises:
            ValueError: If the bundle does not exist in the scope of the caller
        """
        record = self.get_bundle(
            bundle_id,
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        return {
            "bundle_id": record["bundle_id"],
            "doc_id": record["doc_id"],
            "replay_text": record["replay_text"],
            "artifact": record["artifact"],
            "artifact_toon": record["artifact_toon"],
            "audit": deepcopy(record["audit"]),
        }


HandoffBundleRegistry._instances = AccountObjects(HandoffBundleRegistry)
