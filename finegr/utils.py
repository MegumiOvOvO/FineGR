"""Common utilities for seeding, device selection, safe normalization, and file hashing."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve a PyTorch device string ('auto', 'cpu', 'cuda', 'cuda:0', etc.)."""
    spec = (device_spec or "auto").strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device_spec}' but CUDA is not available.")
    return device


def safe_l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize along the last dimension with eps inside sqrt for finite gradients at zero."""
    return x / torch.sqrt(x.pow(2).sum(dim=-1, keepdim=True) + eps)


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a NumPy array along the last dimension."""
    arr = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, eps)).astype(np.float32)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    """Compute SHA-256 hex digest of a contiguous NumPy array's raw bytes."""
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
