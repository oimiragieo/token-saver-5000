"""Insert the image into the manifests that ``kubectl kustomize`` has rendered."""

import os
import re
import sys


def render(manifest: str, repository: str, digest: str) -> str:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("IMAGE_DIGEST must be sha256: followed by 64 hexadecimal digits")
    if not re.fullmatch(r"[a-z0-9._-]+/[a-z0-9._-]+", repository.lower()):
        raise ValueError("The repository must have the form owner/name")
    image = f"ghcr.io/{repository.lower()}@{digest}"
    rendered, count = re.subn(
        r"(?m)^([ \t]*(?:- )?image: )TOKEN_SAVER_IMAGE[ \t]*$", rf"\g<1>{image}", manifest
    )
    if count != 1:
        raise ValueError("The manifest must contain TOKEN_SAVER_IMAGE exactly once")
    return rendered


if __name__ == "__main__":
    sys.stdout.write(
        render(
            sys.stdin.read(),
            os.environ.get("GITHUB_REPOSITORY", "oimiragieo/token-saver-5000"),
            os.environ.get("IMAGE_DIGEST", ""),
        )
    )
