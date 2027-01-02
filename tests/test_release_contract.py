"""The deployment files use a fixed image digest. Nothing is pushed or applied to a cluster."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["quickstart.sh", "validate.sh"])
def test_manual_scripts_render_the_digest_before_any_apply(name):
    script = (ROOT / "deployment/kubernetes" / name).read_text(encoding="utf-8")
    assert "render_release.py" in script
    assert script.index("render_release.py") < script.index("kubectl apply")
    assert 'kubectl kustomize "$SCRIPT_DIR"' in script
    assert 'kubectl apply -f "$DEPLOYMENT"' in script
    assert "trap " in script
    assert not re.search(r"kubectl apply .*?-k ", script)
    assert "images:" not in (ROOT / "deployment/kubernetes/kustomization.yaml").read_text()
    assert "token-saver-5000:latest" not in (ROOT / "docker-compose.yml").read_text()


@pytest.mark.parametrize("bad", ["latest", "v0.1", "sha256:1234", "sha256:" + "0" * 64 + "\n"])
def test_render_rejects_mutable_or_malformed_refs(bad):
    from scripts.render_release import render

    with pytest.raises(ValueError):
        render("image: TOKEN_SAVER_IMAGE", "org/project", bad)


def test_render_requires_one_placeholder_and_a_digest():
    from scripts.render_release import render

    source = (ROOT / "deployment/kubernetes/deployment.yaml").read_text()
    digest = "sha256:" + "1234abcd" * 8
    result = render(source, "Org/Project", digest)
    assert f"image: ghcr.io/org/project@{digest}" in result
    with pytest.raises(ValueError):
        render(result, "org/project", digest)
    with pytest.raises(ValueError):
        render(source + source, "org/project", digest)
