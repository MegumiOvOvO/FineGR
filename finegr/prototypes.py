"""Multimodal item latent representations via soft-whitened truncated SVD.

Default P11 configuration:
  - Row L2-normalization -> column centering -> truncated SVD (X ~ U S V^T)
  - Soft-whitening: U_d * S_d^{0.5} with deterministic pivot sign alignment
  - Row L2-normalization to unit vectors v_{i,m} in R^{256} for m in {Text, Vision}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .utils import sha256_array, sha256_file


def build_svd_prototypes(
    text_emb: np.ndarray,
    vision_emb: np.ndarray,
    proto_dim: int = 256,
    svd_power: float = 0.5,
) -> np.ndarray:
    """Compute unit-normalized soft-whitened SVD item latents of shape (N, 2, proto_dim).

    Args:
        text_emb: Raw text feature matrix of shape (N, D_T).
        vision_emb: Raw visual feature matrix of shape (N, D_V).
        proto_dim: Output prototype dimensionality (default 256).
        svd_power: Singular value exponent (default 0.5 for soft whitening).

    Returns:
        Array of shape (N, 2, proto_dim), dtype float32, unit-normalized per modality.
    """
    if not np.isfinite(svd_power):
        raise ValueError(f"svd_power must be finite, got {svd_power}")
    if len(text_emb) != len(vision_emb):
        raise ValueError(
            f"Text ({len(text_emb)}) and vision ({len(vision_emb)}) embedding counts differ."
        )

    out = []
    for raw in (text_emb, vision_emb):
        x = np.asarray(raw, dtype=np.float32)
        x = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
        xc = x - x.mean(axis=0, keepdims=True)
        d_eff = min(proto_dim, xc.shape[0], xc.shape[1])
        u, s, _ = np.linalg.svd(xc, full_matrices=False)
        kept = u[:, :d_eff]
        if svd_power == 1.0:
            proj = kept * s[:d_eff]
        else:
            columns = np.arange(d_eff)
            pivots = np.argmax(np.abs(kept), axis=0)
            signs = np.where(kept[pivots, columns] < 0, -1.0, 1.0).astype(kept.dtype)
            proj = (kept * signs) * (np.maximum(s[:d_eff], 1e-12) ** float(svd_power))
        if d_eff < proto_dim:
            proj = np.pad(proj, ((0, 0), (0, proto_dim - d_eff)))
        proj = proj / (np.linalg.norm(proj, axis=-1, keepdims=True) + 1e-12)
        out.append(proj.astype(np.float32))
    return np.stack(out, axis=1)


def load_or_build_item_latents(
    *,
    prototypes_npz: Path | None = None,
    text_emb_path: Path | None = None,
    vision_emb_path: Path | None = None,
    proto_dim: int = 256,
    svd_power: float = 0.5,
) -> tuple[np.ndarray, str]:
    """Load precomputed item latents from `.npz` or build them from raw text/vision `.npy` embeddings."""
    if prototypes_npz is not None:
        raw = np.load(prototypes_npz)
        latents = raw["item_latents"].astype(np.float32)
        return latents, sha256_file(prototypes_npz)

    if text_emb_path is None or vision_emb_path is None:
        raise ValueError("Provide either --prototypes-npz or both --text-emb and --vision-emb.")

    text_emb = np.load(text_emb_path)
    vision_emb = np.load(vision_emb_path)
    latents = build_svd_prototypes(
        text_emb=text_emb,
        vision_emb=vision_emb,
        proto_dim=proto_dim,
        svd_power=svd_power,
    )
    return latents, sha256_array(latents)
