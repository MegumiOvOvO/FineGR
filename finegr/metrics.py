"""Exact retrieval metrics, paired-choice BiAcc/MatchAcc, and paired bootstrap CIs."""

from __future__ import annotations

import math

import numpy as np


FREQ_BINS = ("0", "1-5", "6-20", "21-100", "101+")


def freq_bin(count: int) -> str:
    """Bucket an item by its training target occurrence count."""
    if count == 0:
        return "0"
    if count <= 5:
        return "1-5"
    if count <= 20:
        return "6-20"
    if count <= 100:
        return "21-100"
    return "101+"


def expected_all_metrics(
    scores: np.ndarray,
    target_pos: int | None,
    tie_eps: float = 1e-12,
) -> tuple[float, float, float, float, float]:
    """Exact tie-averaged (HR@1, HR@5, NDCG@5, HR@10, NDCG@10) for one candidate score vector."""
    if target_pos is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    t_sc = float(scores[target_pos])
    gt = int(np.sum(scores > t_sc + tie_eps))
    eq = int(np.sum(np.abs(scores - t_sc) <= tie_eps))
    hr1 = hr5 = ndcg5 = hr10 = ndcg10 = 0.0
    for rank in range(gt + 1, gt + eq + 1):
        if rank <= 1:
            hr1 += 1.0
        if rank <= 5:
            hr5 += 1.0
            ndcg5 += 1.0 / math.log2(rank + 1.0)
        if rank <= 10:
            hr10 += 1.0
            ndcg10 += 1.0 / math.log2(rank + 1.0)
    return hr1 / eq, hr5 / eq, ndcg5 / eq, hr10 / eq, ndcg10 / eq


def compute_target_macro(targets: np.ndarray, values: np.ndarray) -> float:
    """Compute unweighted mean of a per-request metric across unique target items."""
    _, inv, counts = np.unique(targets, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=values)
    return float((sums / counts).mean())


def compute_paired_choice_metrics(
    margin_u: np.ndarray,
    margin_v: np.ndarray,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute BiAcc, MatchAcc, BothCorrect, BothWrong, SameDir, and TieRate on matched user pairs.

    Args:
        margin_u: s(u, i) - s(u, j) for each pair (u -> i, v -> j).
        margin_v: s(v, i) - s(v, j) for each pair (u -> i, v -> j).
        eps: Tie threshold (default 1e-6, applied to log-score margins for generative models).
    """
    du = np.asarray(margin_u, dtype=np.float64)
    dv = np.asarray(margin_v, dtype=np.float64)

    def _win(x: np.ndarray) -> np.ndarray:
        return np.where(x > eps, 1.0, np.where(x < -eps, 0.0, 0.5))

    wu = _win(du)
    wv = _win(-dv)
    bi_acc = 0.5 * (wu + wv)
    match_acc = _win(du - dv)
    both_correct = (du > eps) & (-dv > eps)
    both_wrong = (du < -eps) & (-dv < -eps)
    same_dir = ((du > eps) & (dv > eps)) | ((du < -eps) & (dv < -eps))
    tie = (np.abs(du) <= eps) | (np.abs(dv) <= eps)
    return {
        "n_pairs": int(len(du)),
        "BiAcc": float(bi_acc.mean()),
        "MatchAcc": float(match_acc.mean()),
        "BothCorrect": float(both_correct.mean()),
        "BothWrong": float(both_wrong.mean()),
        "SameDir": float(same_dir.mean()),
        "TieRate": float(tie.mean()),
    }


def paired_bootstrap_ci(
    diff: np.ndarray,
    *,
    draws: int = 5000,
    seed: int = 20261201,
) -> tuple[float, float, float]:
    """Compute point estimate and 95% percentile paired bootstrap interval."""
    arr = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(draws, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)
