"""src/embeddings.py imports enable_progress_bars from huggingface_hub.utils.tqdm.

The same name in huggingface_hub.utils is deprecated.
"""

import runpy
import sys
import types
from unittest.mock import MagicMock, patch

from src import embeddings


def _make_fake_hf_tqdm(enable_fn=None):
    tqdm_mod = types.ModuleType("huggingface_hub.utils.tqdm")
    if enable_fn is None:
        enable_fn = MagicMock()
    tqdm_mod.enable_progress_bars = enable_fn
    return tqdm_mod


def test_enable_progress_bars_imported_from_tqdm_submodule():
    """The function of the tqdm submodule is called when the module body runs."""
    hf_mod = types.ModuleType("huggingface_hub")
    hf_utils = types.ModuleType("huggingface_hub.utils")
    hf_tqdm = _make_fake_hf_tqdm()

    with patch.dict(
        sys.modules,
        {
            "huggingface_hub": hf_mod,
            "huggingface_hub.utils": hf_utils,
            "huggingface_hub.utils.tqdm": hf_tqdm,
        },
    ):
        # Run the module body again without replacing the application's model singleton.
        runpy.run_path(embeddings.__file__, run_name="src._embeddings_probe")

        assert (
            hf_tqdm.enable_progress_bars.called
        ), "enable_progress_bars() was not imported from huggingface_hub.utils.tqdm"


def test_enable_progress_bars_import_failure_is_swallowed():
    """The module loads when huggingface_hub is not installed."""
    with patch.dict(
        sys.modules,
        {
            "huggingface_hub": None,
            "huggingface_hub.utils": None,
            "huggingface_hub.utils.tqdm": None,
        },
    ):
        probe = runpy.run_path(embeddings.__file__, run_name="src._embeddings_probe")
        assert "EmbeddingManager" in probe
