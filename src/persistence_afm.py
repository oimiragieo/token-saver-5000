"""Store AFM conversations as JSON files."""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from .account_registry import account_digest, registry_account
from .atomic_io import read_json
from .persistence_files import PERSISTENCE_FORMAT_VERSION, ConfinedFiles
from .persistence_messages import deserialize_message, serialize_message
from .safe_identifier import validate_safe_storage_id

logger = logging.getLogger("persistence")


class AFMHistoryFiles(ConfinedFiles):
    """Conversation storage of ``PersistenceManager``."""

    afm_dir: Path

    def _serialize_message_safe(self, msg: Any) -> dict[str, Any]:
        return serialize_message(msg)

    def _deserialize_message_safe(self, msg_data: dict[str, Any]) -> Any:
        return deserialize_message(msg_data)

    def _afm_storage_dir(self) -> Path:
        """Return the directory of the AFM files. Each account has its own directory."""
        owner = registry_account.get()
        if owner is None:
            return self.afm_dir
        acct_dir = self.afm_dir / "accounts" / account_digest(owner)
        acct_dir.mkdir(parents=True, exist_ok=True)
        return acct_dir

    def save_afm_history(
        self,
        session_id: str,
        messages: list[Any],
        turn_counter: int,
        metadata: dict | None = None,
    ) -> bool:
        """Save the history of an AFM conversation.

        The vectors of the messages are stored in a separate NumPy file.

        Returns:
            False if the session ID is not valid or the history could not be saved. The log contains
            the reason
        """
        if not session_id or not isinstance(session_id, str):
            logger.error("Rejected empty or non-string session_id for save_afm_history")
            return False
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            logger.error(f"Rejected unsafe session_id for save_afm_history: {id_error}")
            return False

        try:
            afm_dir = self._afm_storage_dir()
            history_file = afm_dir / f"{session_id}.json"
            embeddings_file = afm_dir / f"{session_id}_embeddings.npz"

            safe_messages = [self._serialize_message_safe(msg) for msg in messages]

            embeddings_list = []
            for i, msg_data in enumerate(safe_messages):
                if "embedding" in msg_data and msg_data["embedding"]:
                    embeddings_list.append((i, msg_data.pop("embedding")))

            data = {
                "_format_version": PERSISTENCE_FORMAT_VERSION,
                "session_id": session_id,
                "messages": safe_messages,
                "turn_counter": turn_counter,
                "metadata": metadata or {},
            }

            self._atomic_write_json(history_file, data)

            if embeddings_list:
                indices = np.array([e[0] for e in embeddings_list])
                embeddings = np.array([e[1] for e in embeddings_list])
                self._atomic_write_npz(embeddings_file, indices=indices, embeddings=embeddings)
            else:
                # The vectors are found by position, so old ones would belong to other messages.
                embeddings_file.unlink(missing_ok=True)

            logger.info(f"Saved AFM history {session_id} ({len(messages)} messages)")
            return True

        except Exception as e:
            logger.error(f"Failed to save AFM history {session_id}: {e}")
            return False

    def load_afm_history(self, session_id: str) -> dict[str, Any] | None:
        """Return the history of an AFM conversation.

        Returns:
            Dictionary with ``messages``, ``turn_counter`` and ``metadata``, or None if the history
            does not exist or cannot be loaded

        Raises:
            ValueError: If only a pickle file exists for the session
        """
        if not session_id or not isinstance(session_id, str):
            logger.error("Rejected empty or non-string session_id for load_afm_history")
            return None
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            logger.error(f"Rejected unsafe session_id for load_afm_history: {id_error}")
            return None

        try:
            afm_dir = self._afm_storage_dir()
            json_file = afm_dir / f"{session_id}.json"
            embeddings_file = afm_dir / f"{session_id}_embeddings.npz"
            legacy_pickle = afm_dir / f"{session_id}.pkl"

            if json_file.exists():
                data = read_json(json_file)

                if embeddings_file.exists():
                    npz_data = np.load(embeddings_file, allow_pickle=False)
                    indices = npz_data["indices"]
                    embeddings = npz_data["embeddings"]

                    # A history with incomplete embeddings is still loaded.
                    for idx, emb in zip(indices, embeddings, strict=False):
                        if idx < len(data["messages"]):
                            data["messages"][idx]["embedding"] = emb.tolist()

                data["messages"] = [self._deserialize_message_safe(msg) for msg in data["messages"]]

                logger.info(f"Loaded AFM history {session_id} ({len(data['messages'])} messages)")
                return data

            # Loading a pickle file can run arbitrary code (CWE-502), so it is rejected.
            elif legacy_pickle.exists():
                raise ValueError(
                    f"The AFM session '{session_id}' is stored as a pickle file.\n"
                    f"  File: {legacy_pickle}\n"
                    f"\n"
                    f"The server does not load pickle files, because they can run arbitrary code.\n"
                    f"Convert the file to the current format:\n"
                    f"\n"
                    f"  python scripts/migrate_pickle.py\n"
                    f"\n"
                    f"Or delete the file and start the session again."
                )

            return None

        except json.JSONDecodeError as e:
            # JSONDecodeError is a ValueError. A damaged file must not look like a rejected one.
            logger.warning(f"Corrupted JSON in AFM history {session_id}: {e}")
            return None
        except ValueError:
            # The caller has to see why a file was rejected.
            raise
        except Exception as e:
            logger.error(f"Failed to load AFM history {session_id}: {e}")
            return None

    def list_afm_sessions(self) -> list[str]:
        """Return the IDs of all stored AFM sessions, including sessions in pickle files."""
        try:
            afm_dir = self._afm_storage_dir()
            session_ids = set()

            for f in afm_dir.glob("*.json"):
                session_ids.add(f.stem)

            for f in afm_dir.glob("*.pkl"):
                session_ids.add(f.stem)

            return sorted(session_ids)
        except Exception as e:
            logger.error(f"Failed to list AFM sessions: {e}")
            return []

    def delete_afm_history(self, session_id: str) -> bool:
        """Delete the history of an AFM conversation in every file format.

        Returns:
            False if the history does not exist or could not be deleted
        """
        if not session_id or not isinstance(session_id, str):
            logger.error("Rejected empty or non-string session_id for delete_afm_history")
            return False
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            logger.error(f"Rejected unsafe session_id for delete_afm_history: {id_error}")
            return False

        deleted = False

        try:
            afm_dir = self._afm_storage_dir()
            files_to_delete = [
                afm_dir / f"{session_id}.json",
                afm_dir / f"{session_id}.pkl",
                afm_dir / f"{session_id}_embeddings.npz",
            ]

            for f in files_to_delete:
                if f.exists():
                    f.unlink()
                    deleted = True

            if deleted:
                logger.info(f"Deleted AFM history {session_id}")

            return deleted

        except Exception as e:
            logger.error(f"Failed to delete AFM history {session_id}: {e}")
            return False
