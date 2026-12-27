"""Fill the single deployment image slot after kubectl kustomize renders it."""

import os
import re
import sys


def render(manifest: str, repository: str, digest: str) -> str:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Expected the pushed image digest (sha256 and 64 hex digits)")
    if not re.fullmatch(r"[a-z0-9._-]+/[a-z0-9._-]+", repository.lower()):
        raise ValueError("Expected owner/repository")
    image = f"ghcr.io/{repository.lower()}@{digest}"
    rendered, count = re.subn(
        r"(?m)^([ \t]*(?:- )?image: )TOKEN_SAVER_IMAGE[ \t]*$", rf"\g<1>{image}", manifest
    )
    if count != 1:
        raise ValueError("Expected exactly one TOKEN_SAVER_IMAGE placeholder")
    return rendered


if __name__ == "__main__":
    sys.stdout.write(
        render(
            sys.stdin.read(),
            os.environ.get("GITHUB_REPOSITORY", "oimiragieo/token-saver-5000"),
            os.environ.get("IMAGE_DIGEST", ""),
        )
    )
