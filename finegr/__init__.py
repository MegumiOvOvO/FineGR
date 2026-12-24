"""FineGR (P11): Balanced Spherical Residual Quantization & Prefix-Conditioned Personalized Decoding."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("USE_FLAX", "0")

# Guard against ABI-mismatched optional packages (e.g., NumPy 2.x with NumPy-1.x-compiled
# sklearn/datasets/pandas) that crash transformers' optional dependency probes even though
# FineGR does not use them.
_ORIG_FIND_SPEC = importlib.util.find_spec
_OPTIONAL_PROBES = {"sklearn": "sklearn.metrics", "datasets": "datasets"}
_PROBE_OK: dict[str, bool] = {}


def _safe_find_spec(name: str, package: str | None = None):
    top = name.split(".", 1)[0]
    probe = _OPTIONAL_PROBES.get(top)
    if probe is not None:
        ok = _PROBE_OK.get(top)
        if ok is None:
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    __import__(probe)
                ok = True
            except Exception:
                ok = False
            _PROBE_OK[top] = ok
        if not ok:
            return None
    return _ORIG_FIND_SPEC(name, package)


importlib.util.find_spec = _safe_find_spec

from .model import FineGRHead, FineGRT5, VARIANTS
from .prototypes import build_svd_prototypes
from .tokenizer import CleanDualU5RQVAE, CleanU5SphericalRQ, disambiguate_u5, train_u5_tokenizer
from .trie import BranchTrieArrays, BranchTrieModule, build_branch_trie

__version__ = "1.0.0"

__all__ = [
    "BranchTrieArrays",
    "BranchTrieModule",
    "CleanDualU5RQVAE",
    "CleanU5SphericalRQ",
    "FineGRHead",
    "FineGRT5",
    "VARIANTS",
    "build_branch_trie",
    "build_svd_prototypes",
    "disambiguate_u5",
    "train_u5_tokenizer",
]
