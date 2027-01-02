"""Checks that a path from a client is inside an allowed directory (CWE-22).

Relative paths and symbolic links are resolved before the check. The stored documents of the server
are always refused, and the default rules also refuse hidden entries of the home directory.
"""

import logging
import os
import re
from urllib.parse import urlparse
from typing import Any
from collections.abc import Callable

from .data_dir import data_path

logger = logging.getLogger("path_validator")

ALLOWED_DIRS_VARIABLE = "GOTCONTEXT_ALLOWED_DIRS"


def _is_within(path: str, directory: str) -> bool:
    return path == directory or path.startswith(directory.rstrip(os.sep) + os.sep)


def local_access_rules(cwd: str, home_dir: str) -> dict[str, Any]:
    """Return the ``PathValidator`` arguments of a server on the user's own computer.

    ``GOTCONTEXT_ALLOWED_DIRS`` names the readable directories. Without it, tools may read the
    working directory and the home directory, except hidden entries at the top of the home
    directory: these contain SSH keys, cloud credentials and application settings.

    Raises:
        ValueError: If ``GOTCONTEXT_ALLOWED_DIRS`` contains a relative or missing directory
    """
    configured = [
        d for d in os.getenv("GOTCONTEXT_ALLOWED_DIRS", "").split(os.pathsep) if d.strip()
    ]
    if configured:
        directories = [os.path.expanduser(d.strip()) for d in configured]
        for directory in directories:
            if not (os.path.isabs(directory) and os.path.isdir(directory)):
                raise ValueError(
                    f"{ALLOWED_DIRS_VARIABLE} must list existing absolute directories, "
                    f"got {directory!r}"
                )
        return {
            "allowed_base_dirs": [os.path.realpath(d) for d in directories],
            "is_refused": None,
        }

    home, workspace = os.path.realpath(home_dir), os.path.realpath(cwd)

    def is_hidden_home_entry(path: str) -> bool:
        if not _is_within(path, home) or path == home:
            return False
        # A workspace above the home directory, such as "/", does not allow its hidden entries.
        if workspace != home and _is_within(workspace, home) and _is_within(path, workspace):
            return False
        return os.path.relpath(path, home).startswith(".")

    return {"allowed_base_dirs": [workspace, home], "is_refused": is_hidden_home_entry}


def default_path_validator(cwd: str, home_dir: str) -> "PathValidator":
    """Return the validator of a server on the user's own computer."""
    return PathValidator(**local_access_rules(cwd, home_dir))


class PathValidator:
    """Checks that paths are inside the allowed directories.

    Relative paths, ``..`` and symbolic links are resolved first, so they cannot lead outside.

    Example:
        >>> validator = PathValidator(allowed_base_dirs=["/home/user/project"])
        >>> validator.validate("/home/user/project/docs/file.txt")
        '/home/user/project/docs/file.txt'
        >>> validator.validate("../../etc/passwd")
        ValueError: Access denied: file_path must be within allowed directories
    """

    def __init__(
        self,
        allowed_base_dirs: list[str] | None = None,
        is_refused: Callable[[str], bool] | None = None,
    ):
        """Create a validator.

        Args:
            allowed_base_dirs: Allowed directories. The default is the working directory. An empty
                list refuses every path
            is_refused: Function that returns True for a resolved path that must be refused although
                it is inside an allowed directory
        """
        self._is_refused = is_refused
        if allowed_base_dirs is None:
            self.allowed_base_dirs = [os.path.realpath(os.getcwd())]
        else:
            self.allowed_base_dirs = [
                os.path.normpath(os.path.realpath(d)) for d in allowed_base_dirs
            ]

        # The most specific directory comes first.
        self.allowed_base_dirs.sort(key=len, reverse=True)

        logger.info(
            f"PathValidator initialized with {len(self.allowed_base_dirs)} allowed directories"
        )
        for base_dir in self.allowed_base_dirs:
            logger.debug(f"Allowed directory: {base_dir}")

    def validate(self, file_path: str) -> str:
        """Return the absolute path if it is allowed.

        Args:
            file_path: Relative or absolute path

        Returns:
            Absolute path with symbolic links resolved

        Raises:
            ValueError: If the path is empty, invalid or not allowed
        """
        if not file_path or not isinstance(file_path, str):
            raise ValueError("file_path must be a non-empty string")

        try:
            abs_path = os.path.normpath(os.path.realpath(file_path))
        except (OSError, ValueError) as e:
            raise ValueError(
                f"Invalid file path: {e}\n" f"Check that the path exists and can be read."
            ) from e

        is_allowed = any(_is_within(abs_path, base_dir) for base_dir in self.allowed_base_dirs)

        if not self.allowed_base_dirs:
            raise ValueError(
                "Access denied: this server does not read local files\n"
                "Send the content instead of a path."
            )

        # The data directory holds the documents of all accounts.
        in_data_dir = _is_within(abs_path, os.path.realpath(data_path()))
        if is_allowed and (in_data_dir or (self._is_refused and self._is_refused(abs_path))):
            raise ValueError(
                "Access denied: this path holds credentials, settings or stored documents\n"
                f"Attempted path: {file_path}\n"
                f"Name the directories that may be read in {ALLOWED_DIRS_VARIABLE}."
            )

        if not is_allowed:
            allowed_str = "\n   ".join(self.allowed_base_dirs)
            raise ValueError(
                f"Access denied: file_path must be within allowed directories\n"
                f"Allowed directories:\n   {allowed_str}\n"
                f"Attempted path: {file_path}\n"
                f"Use a path in one of the allowed directories."
            )

        logger.debug(f"Path validated: {file_path} → {abs_path}")
        return abs_path

    def is_allowed(self, file_path: str) -> bool:
        """Tell whether ``validate`` accepts a path."""
        try:
            self.validate(file_path)
            return True
        except ValueError:
            return False

    def get_allowed_directories(self) -> list[str]:
        """Return the absolute paths of the allowed directories."""
        return self.allowed_base_dirs.copy()

    def add_allowed_directory(self, directory: str) -> None:
        """Allow another directory.

        Raises:
            ValueError: If the directory does not exist
        """
        if not os.path.isdir(directory):
            raise ValueError(f"Directory does not exist: {directory}")

        abs_dir = os.path.normpath(os.path.realpath(directory))

        if abs_dir not in self.allowed_base_dirs:
            self.allowed_base_dirs.append(abs_dir)
            self.allowed_base_dirs.sort(key=len, reverse=True)
            logger.info(f"Added allowed directory: {abs_dir}")

    def validate_web_url(self, url: str) -> str:
        """Return the URL if a connector may use it. It must be HTTP(S) without credentials."""
        if not url or not isinstance(url, str):
            raise ValueError("url must be a non-empty string")
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("url must be an absolute HTTP or HTTPS URL")
        if parsed.username or parsed.password:
            raise ValueError("url must not contain credentials")
        return url

    def validate_github_repo(self, repo: str) -> str:
        """Return the repository name if it has the form ``owner/repo``."""
        if not repo or not isinstance(repo, str):
            raise ValueError("repo must be a non-empty string")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo.strip()):
            raise ValueError("repo must have the form 'owner/repo'")
        return repo.strip()

    def validate_s3_bucket(self, bucket: str) -> str:
        """Return the S3 bucket name if it is valid."""
        if not bucket or not isinstance(bucket, str):
            raise ValueError("bucket must be a non-empty string")
        bucket = bucket.strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket) or ".." in bucket:
            raise ValueError("bucket is not a valid S3 bucket name")
        return bucket.strip()

    def remove_allowed_directory(self, directory: str) -> None:
        """Remove a directory from the allowed directories.

        Raises:
            ValueError: If the directory is not in the list
        """
        abs_dir = os.path.normpath(os.path.realpath(directory))

        if abs_dir not in self.allowed_base_dirs:
            raise ValueError(f"Directory not in allowed list: {abs_dir}")

        self.allowed_base_dirs.remove(abs_dir)
        logger.info(f"Removed allowed directory: {abs_dir}")
