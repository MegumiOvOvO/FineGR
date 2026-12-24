"""Stage 1 (U5): Balanced Spherical Residual Quantization with D1 Collaborative Alignment.

Implements the exact U5 (`U5_d1collab_softalpha`) upstream tokenizer used by FineGR (P11):
  1. Directional codeword assignment on the unit sphere S^{63}.
  2. Training-only (`seq[:-2]`) smoothed SPPMI collaborative signal blended at depth 1 (rho = 0.30)
     with observed-subspace renormalization for cold-start items.
  3. All-layer Sinkhorn-Knopp optimal transport balancing during training (epsilon = 0.05, 3 iters)
     and periodic dead-code revival.
  4. Learnable soft residual damping alpha_l = sigmoid(a_l) (initialized at a_l = 1.1, alpha ~ 0.75).
  5. Pure cosine reconstruction + VQ loss (zero auxiliary sibling loss).
  6. Deterministic collision-free SID disambiguation preserving the 3-token prefix when possible.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .utils import safe_l2_normalize, set_seed, sha256_file


TEXT_PREFIXES = ("a", "b", "c", "d")
VISION_PREFIXES = ("A", "B", "C", "D")


def sinkhorn_balanced_assign(
    logits: torch.Tensor,
    epsilon: float = 0.05,
    iters: int = 3,
) -> torch.Tensor:
    """Balanced Sinkhorn-Knopp optimal transport assignment preventing codebook collapse."""
    with torch.no_grad():
        q = torch.exp((logits - logits.max(dim=-1, keepdim=True).values) / epsilon).t()  # (K, B)
        q = q / q.sum().clamp_min(1e-12)
        k_size, batch_size = q.shape
        for _ in range(iters):
            q = q / (q.sum(dim=1, keepdim=True).clamp_min(1e-12) * k_size)
            q = q / (q.sum(dim=0, keepdim=True).clamp_min(1e-12) * batch_size)
        q = q * batch_size
        return q.t().argmax(dim=-1)


def blend_d1(
    sim_content: torch.Tensor,
    sim_collab: torch.Tensor,
    rho: float,
    collab_mask: torch.Tensor,
) -> torch.Tensor:
    """Blend depth-1 content and collaborative similarities with cold-item renormalization."""
    mask_f = collab_mask.to(sim_content.dtype).unsqueeze(-1)
    w_content = 1.0 - rho
    denom = (w_content + rho * mask_f).clamp_min(1e-8)
    return (w_content * sim_content + (rho * mask_f) * sim_collab) / denom


def build_train_sppmi_embeddings(
    inter_json: Path,
    num_items: int,
    latent_dim: int = 64,
    window: int = 10,
    smoothing: float = 10.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly training-only (`seq[:-2]`) smoothed SPPMI spectral collaborative embeddings."""
    inter = json.loads(Path(inter_json).read_text(encoding="utf-8"))
    cooc = np.zeros((num_items, num_items), dtype=np.float64)
    train_counts = np.zeros(num_items, dtype=np.int64)

    for seq in inter.values():
        hist_train = [int(x) for x in seq[:-2]]
        for idx in range(1, len(hist_train)):
            train_counts[hist_train[idx]] += 1
        seq_len = len(hist_train)
        for p in range(seq_len):
            ip = hist_train[p]
            for q in range(p + 1, min(seq_len, p + window + 1)):
                iq = hist_train[q]
                if ip != iq:
                    weight = 1.0 / float(q - p)
                    cooc[ip, iq] += weight
                    cooc[iq, ip] += weight

    deg = cooc.sum(axis=1)
    tot = float(deg.sum())
    collab_valid = (deg > 1e-8) & (train_counts > 0)
    if tot <= 1e-8 or not collab_valid.any():
        return np.zeros((num_items, latent_dim), dtype=np.float32), collab_valid, train_counts

    denom = (deg[:, None] + smoothing) * (deg[None, :] + smoothing)
    ratio = np.where(cooc > 0.0, (cooc * tot) / np.maximum(denom, 1e-12), 1.0)
    sppmi = np.maximum(np.log(np.maximum(ratio, 1.0)), 0.0).astype(np.float32)
    row_norms = np.linalg.norm(sppmi, axis=1, keepdims=True)
    sppmi_norm = np.where(row_norms > 1e-8, sppmi / np.maximum(row_norms, 1e-12), 0.0).astype(np.float32)

    d_eff = min(latent_dim, num_items)
    sp_t = torch.from_numpy(sppmi_norm).to(device)
    gram = 0.5 * (sp_t @ sp_t.t())
    gram = 0.5 * (gram + gram.t())
    evals, evecs = torch.linalg.eigh(gram)
    top_vals = evals[-d_eff:].flip(0).clamp_min(0.0)
    top_vecs = evecs[:, -d_eff:].flip(1)

    max_idx = top_vecs.abs().argmax(dim=0, keepdim=True)
    signs = torch.sign(top_vecs.gather(0, max_idx)).squeeze(0)
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    top_vecs = top_vecs * signs.unsqueeze(0)

    proj = (top_vecs * torch.sqrt(top_vals).pow(0.5).unsqueeze(0)).cpu().numpy().astype(np.float32)
    if d_eff < latent_dim:
        proj = np.pad(proj, ((0, 0), (0, latent_dim - d_eff)))
    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
    x_collab = np.where(norms > 1e-7, proj / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    x_collab[~collab_valid] = 0.0
    return x_collab, collab_valid, train_counts


def export_index_json(codes: np.ndarray, prefixes: tuple[str, ...], path: Path) -> None:
    """Export integer SID matrix (N, L) to MQL4GRec/FineGR JSON token format."""
    payload = {
        str(i): [f"<{prefixes[l]}_{int(codes[i, l])}>" for l in range(codes.shape[1])]
        for i in range(codes.shape[0])
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ModalityAutoEncoder(nn.Module):
    """Two-layer MLP encoder/decoder mapping modality features to/from R^{64}."""

    def __init__(self, in_dim: int, latent_dim: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class CleanU5SphericalRQ(nn.Module):
    """4-layer Spherical Sinkhorn RQ with D1 collaborative signal (rho=0.30) and soft damping alpha_l."""

    def __init__(
        self,
        num_layers: int = 4,
        codebook_size: int = 256,
        latent_dim: int = 64,
        d1_collab_beta: float = 0.30,
        commitment_weight: float = 0.25,
        sk_epsilon: float = 0.05,
        sk_iters: int = 3,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.codebook_size = codebook_size
        self.latent_dim = latent_dim
        self.d1_collab_beta = float(d1_collab_beta)
        self.commitment_weight = float(commitment_weight)
        self.sk_epsilon = float(sk_epsilon)
        self.sk_iters = int(sk_iters)

        self.codebooks = nn.ParameterList([
            nn.Parameter(F.normalize(torch.randn(codebook_size, latent_dim), dim=-1))
            for _ in range(num_layers)
        ])
        self.cb_d1_collab = nn.Parameter(F.normalize(torch.randn(codebook_size, latent_dim), dim=-1))
        # Learnable soft residual damping alpha_l = sigmoid(a_l), initialized near 0.75
        self.alpha_logits = nn.Parameter(torch.full((num_layers,), 1.1))

    def alphas(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logits)

    @torch.no_grad()
    def init_from_data(
        self,
        z: torch.Tensor,
        x_c: torch.Tensor,
        c_mask: torch.Tensor,
        seed: int = 2024,
    ) -> None:
        """Spherical k-means initialization for each residual depth."""
        gen = torch.Generator(device=z.device).manual_seed(seed)
        residual = z.detach().clone()
        n, k = residual.size(0), self.codebook_size
        xc_n = safe_l2_normalize(x_c)
        obs_idx = torch.nonzero(c_mask, as_tuple=False).squeeze(-1)

        for l in range(self.num_layers):
            r_hat = safe_l2_normalize(residual)
            if n >= k:
                idx = torch.randperm(n, generator=gen, device=z.device)[:k]
                centers = r_hat[idx].clone()
            else:
                rep = (k + n - 1) // n
                idx = torch.randperm(n * rep, generator=gen, device=z.device)[:k] % n
                noise = 0.05 * torch.randn((k, self.latent_dim), generator=gen, device=z.device)
                centers = safe_l2_normalize(r_hat[idx] + noise)

            if l == 0 and obs_idx.numel() > 0:
                if obs_idx.numel() >= k:
                    ws = obs_idx[torch.randperm(obs_idx.numel(), generator=gen, device=z.device)[:k]]
                    c_centers = xc_n[ws].clone()
                else:
                    rep = (k + obs_idx.numel() - 1) // obs_idx.numel()
                    ws = obs_idx[torch.randperm(obs_idx.numel() * rep, generator=gen, device=z.device)[:k] % obs_idx.numel()]
                    noise = 0.05 * torch.randn((k, self.latent_dim), generator=gen, device=z.device)
                    c_centers = safe_l2_normalize(xc_n[ws] + noise)
            else:
                c_centers = None

            for _ in range(8):
                if l == 0 and c_centers is not None:
                    sim = blend_d1(r_hat @ centers.t(), xc_n @ c_centers.t(), self.d1_collab_beta, c_mask)
                else:
                    sim = r_hat @ centers.t()
                assign = sim.argmax(dim=-1)
                counts = torch.bincount(assign, minlength=k)
                sums = torch.zeros_like(centers)
                sums.index_add_(0, assign, r_hat)
                ne = counts > 0
                centers[ne] = safe_l2_normalize(sums[ne])
                if l == 0 and c_centers is not None:
                    counts_c = torch.bincount(assign[c_mask], minlength=k)
                    sums_c = torch.zeros_like(c_centers)
                    sums_c.index_add_(0, assign[c_mask], xc_n[c_mask])
                    ne_c = counts_c > 0
                    c_centers[ne_c] = safe_l2_normalize(sums_c[ne_c])

            self.codebooks[l].copy_(centers)
            if l == 0 and c_centers is not None:
                self.cb_d1_collab.copy_(c_centers)
                assign = blend_d1(r_hat @ centers.t(), xc_n @ c_centers.t(), self.d1_collab_beta, c_mask).argmax(dim=-1)
            else:
                assign = (r_hat @ centers.t()).argmax(dim=-1)

            alpha = torch.sigmoid(self.alpha_logits[l])
            e = centers[assign]
            proj = (residual * e).sum(dim=-1, keepdim=True).clamp_min(0.0)
            residual = residual - alpha * proj * e

    @torch.no_grad()
    def revive_dead_codes(
        self,
        z_all: torch.Tensor,
        x_c: torch.Tensor,
        c_mask: torch.Tensor,
        seed: int = 2024,
    ) -> None:
        """Reset unused codewords to the highest-error residual directions."""
        gen = torch.Generator(device=z_all.device).manual_seed(seed)
        residual = z_all.detach().clone()
        xc_n = safe_l2_normalize(x_c)

        for l in range(self.num_layers):
            r_hat = safe_l2_normalize(residual)
            cb = safe_l2_normalize(self.codebooks[l])
            if l == 0:
                cbc = safe_l2_normalize(self.cb_d1_collab)
                sims = blend_d1(r_hat @ cb.t(), xc_n @ cbc.t(), self.d1_collab_beta, c_mask)
            else:
                sims = r_hat @ cb.t()
            best_sim, assign = sims.max(dim=-1)
            counts = torch.bincount(assign, minlength=self.codebook_size)
            dead = torch.nonzero(counts == 0, as_tuple=False).squeeze(-1)
            if dead.numel() > 0:
                n_rev = min(dead.numel(), r_hat.size(0))
                worst = torch.argsort(best_sim)[:n_rev]
                noise = 0.01 * torch.randn((n_rev, self.latent_dim), generator=gen, device=z_all.device)
                self.codebooks[l].data[dead[:n_rev]] = safe_l2_normalize(r_hat[worst] + noise)
                cb = safe_l2_normalize(self.codebooks[l])
                if l == 0 and c_mask.any():
                    bs_w = best_sim.masked_fill(~c_mask, float("inf"))
                    nw = int(c_mask.sum().item())
                    wc = torch.argsort(bs_w)[: min(n_rev, nw)]
                    if wc.numel() < n_rev:
                        wc = wc[torch.arange(n_rev, device=z_all.device) % wc.numel()]
                    noise_c = 0.01 * torch.randn((n_rev, self.latent_dim), generator=gen, device=z_all.device)
                    self.cb_d1_collab.data[dead[:n_rev]] = safe_l2_normalize(xc_n[wc] + noise_c)
                    cbc = safe_l2_normalize(self.cb_d1_collab)
                    assign = blend_d1(r_hat @ cb.t(), xc_n @ cbc.t(), self.d1_collab_beta, c_mask).argmax(dim=-1)
                else:
                    assign = (r_hat @ cb.t()).argmax(dim=-1)

            alpha = torch.sigmoid(self.alpha_logits[l])
            e = cb[assign]
            proj = (residual * e).sum(dim=-1, keepdim=True).clamp_min(0.0)
            residual = residual - alpha * proj * e

    def normalized_codebooks(self) -> torch.Tensor:
        return torch.stack([safe_l2_normalize(cb) for cb in self.codebooks], dim=0)

    def forward(
        self,
        z: torch.Tensor,
        x_c: torch.Tensor,
        c_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        residual = z
        z_q_alpha = torch.zeros_like(z)
        vq_loss = z.new_zeros(())
        batch_size = z.size(0)
        xc_n = safe_l2_normalize(x_c)

        for l in range(self.num_layers):
            r_hat = safe_l2_normalize(residual)
            cb = safe_l2_normalize(self.codebooks[l])
            sim_m = r_hat @ cb.t()

            if l == 0:
                cbc = safe_l2_normalize(self.cb_d1_collab)
                sim = blend_d1(sim_m, xc_n @ cbc.t(), self.d1_collab_beta, c_mask)
            else:
                cbc = None
                sim = sim_m

            if self.training and batch_size >= 16:
                idx = sinkhorn_balanced_assign(sim.detach(), epsilon=self.sk_epsilon, iters=self.sk_iters)
            else:
                idx = sim.argmax(dim=-1)

            e = cb[idx]
            vq_step = (
                (1.0 - (e * r_hat.detach()).sum(dim=-1)).mean()
                + self.commitment_weight * (1.0 - (r_hat * e.detach()).sum(dim=-1)).mean()
            )
            if l == 0 and cbc is not None and c_mask.any():
                ec = cbc[idx[c_mask]]
                vq_step = vq_step + 0.5 * (1.0 - (ec * xc_n[c_mask].detach()).sum(dim=-1)).mean()
            vq_loss = vq_loss + vq_step

            alpha = torch.sigmoid(self.alpha_logits[l])
            proj_e = ((residual * e).sum(dim=-1, keepdim=True).clamp_min(0.0) * e).detach()
            q_step_alpha = alpha * proj_e
            z_q_alpha = z_q_alpha + q_step_alpha
            residual = residual - q_step_alpha.detach()

        # Straight-through to encoder z, live reconstruction gradient to alpha_l, VQ gradient to codebooks
        z_q_st = (z - z.detach()) + z_q_alpha
        return {"z_q": z_q_st, "vq_loss": vq_loss / self.num_layers}


class CleanDualU5RQVAE(nn.Module):
    """Dual-route (Text + Vision) U5 Balanced Spherical RQ-VAE."""

    def __init__(
        self,
        text_dim: int,
        vision_dim: int,
        *,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 4,
        codebook_size: int = 256,
        d1_collab_beta: float = 0.30,
        commitment_weight: float = 0.25,
        sk_epsilon: float = 0.05,
        sk_iters: int = 3,
    ):
        super().__init__()
        self.text_ae = ModalityAutoEncoder(text_dim, latent_dim, hidden_dim)
        self.vision_ae = ModalityAutoEncoder(vision_dim, latent_dim, hidden_dim)
        self.text_rq = CleanU5SphericalRQ(
            num_layers=num_layers,
            codebook_size=codebook_size,
            latent_dim=latent_dim,
            d1_collab_beta=d1_collab_beta,
            commitment_weight=commitment_weight,
            sk_epsilon=sk_epsilon,
            sk_iters=sk_iters,
        )
        self.vision_rq = CleanU5SphericalRQ(
            num_layers=num_layers,
            codebook_size=codebook_size,
            latent_dim=latent_dim,
            d1_collab_beta=d1_collab_beta,
            commitment_weight=commitment_weight,
            sk_epsilon=sk_epsilon,
            sk_iters=sk_iters,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        x_v: torch.Tensor,
        x_c: torch.Tensor,
        c_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        xt_n = safe_l2_normalize(x_t)
        xv_n = safe_l2_normalize(x_v)
        z_t = self.text_ae.encode(xt_n)
        z_v = self.vision_ae.encode(xv_n)
        ot = self.text_rq(z_t, x_c, c_mask)
        ov = self.vision_rq(z_v, x_c, c_mask)
        rec_t = self.text_ae.decode(ot["z_q"])
        rec_v = self.vision_ae.decode(ov["z_q"])
        loss_rec = (
            (1.0 - (safe_l2_normalize(rec_t) * xt_n).sum(dim=-1)).mean()
            + (1.0 - (safe_l2_normalize(rec_v) * xv_n).sum(dim=-1)).mean()
        )
        loss_vq = ot["vq_loss"] + ov["vq_loss"]
        return {"loss": loss_rec + loss_vq, "rec": loss_rec, "vq": loss_vq}


@torch.no_grad()
def disambiguate_u5(
    z: torch.Tensor,
    rq: CleanU5SphericalRQ,
    x_c: torch.Tensor,
    c_mask: torch.Tensor,
) -> tuple[np.ndarray, float]:
    """Extract unique L-token SIDs for every item, resolving collisions by descending final-level score."""
    residual = z.detach().clone()
    xc_n = safe_l2_normalize(x_c)
    n, depth, k_size = z.size(0), rq.num_layers, rq.codebook_size
    raw_codes = torch.zeros((n, depth), dtype=torch.long, device=z.device)
    last_sims = None

    for l in range(depth):
        r_hat = safe_l2_normalize(residual)
        cb = safe_l2_normalize(rq.codebooks[l])
        if l == 0:
            sims = blend_d1(r_hat @ cb.t(), xc_n @ safe_l2_normalize(rq.cb_d1_collab).t(), rq.d1_collab_beta, c_mask)
        else:
            sims = r_hat @ cb.t()
        idx = sims.argmax(dim=-1)
        raw_codes[:, l] = idx
        if l == depth - 1:
            last_sims = sims.cpu().numpy()
        alpha = torch.sigmoid(rq.alpha_logits[l])
        e = cb[idx]
        proj = (residual * e).sum(dim=-1, keepdim=True).clamp_min(0.0)
        residual = residual - alpha * proj * e

    codes = raw_codes.cpu().numpy().astype(np.int64)
    raw_coll = 1.0 - len({tuple(r.tolist()) for r in codes}) / max(1, n)

    buckets: dict[tuple[int, ...], list[int]] = {}
    for iid in range(n):
        buckets.setdefault(tuple(codes[iid].tolist()), []).append(iid)

    resolved = np.copy(codes)
    used: set[tuple[int, ...]] = set()
    to_reassign: list[int] = []
    for tup, members in buckets.items():
        if len(members) == 1:
            used.add(tup)
        else:
            ordered = sorted(members, key=lambda i: float(last_sims[i, resolved[i, depth - 1]]), reverse=True)
            used.add(tup)
            to_reassign.extend(ordered[1:])

    for iid in to_reassign:
        pref = tuple(resolved[iid, : depth - 1].tolist())
        order = np.argsort(-last_sims[iid])
        placed = False
        for cand in order:
            cand_t = pref + (int(cand),)
            if cand_t not in used:
                resolved[iid, depth - 1] = int(cand)
                used.add(cand_t)
                placed = True
                break
        if not placed and depth >= 2:
            pref2 = tuple(resolved[iid, : depth - 2].tolist())
            for c2 in range(k_size):
                for cand in order:
                    cand_t = pref2 + (c2, int(cand))
                    if cand_t not in used:
                        resolved[iid, depth - 2] = c2
                        resolved[iid, depth - 1] = int(cand)
                        used.add(cand_t)
                        placed = True
                        break
                if placed:
                    break
        if not placed:
            raise RuntimeError(f"Unable to disambiguate colliding SID for item {iid}.")

    if len({tuple(r.tolist()) for r in resolved}) != n:
        raise RuntimeError("Collision resolution failed to yield unique SIDs for all items.")
    return resolved, raw_coll


def train_u5_tokenizer(
    *,
    dataset: str,
    text_emb_path: Path,
    vision_emb_path: Path,
    inter_json: Path,
    output_dir: Path,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    latent_dim: int = 64,
    hidden_dim: int = 256,
    num_layers: int = 4,
    codebook_size: int = 256,
    d1_collab_beta: float = 0.30,
    seed: int = 2024,
) -> dict:
    """Train dual-route U5 spherical quantizer and export collision-free text & vision SID indices."""
    set_seed(seed)
    t0 = time.perf_counter()

    t_raw = np.load(text_emb_path).astype(np.float32)
    v_raw = np.load(vision_emb_path).astype(np.float32)
    if len(t_raw) != len(v_raw):
        raise ValueError(f"Text ({len(t_raw)}) and vision ({len(v_raw)}) item counts do not match.")

    t_np = t_raw - t_raw.mean(axis=0, keepdims=True)
    v_np = v_raw - v_raw.mean(axis=0, keepdims=True)
    t_np = (t_np / (np.linalg.norm(t_np, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)
    v_np = (v_np / (np.linalg.norm(v_np, axis=-1, keepdims=True) + 1e-12)).astype(np.float32)

    n_items = len(t_np)
    xc_np, cval_np, _ = build_train_sppmi_embeddings(
        inter_json=inter_json,
        num_items=n_items,
        latent_dim=latent_dim,
        device=device,
    )

    x_t = torch.from_numpy(t_np).to(device)
    x_v = torch.from_numpy(v_np).to(device)
    xc_t = torch.from_numpy(xc_np).to(device)
    cval_t = torch.from_numpy(cval_np).to(device)

    model = CleanDualU5RQVAE(
        text_dim=x_t.size(1),
        vision_dim=x_v.size(1),
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        codebook_size=codebook_size,
        d1_collab_beta=d1_collab_beta,
    ).to(device)

    with torch.no_grad():
        model.text_rq.init_from_data(model.text_ae.encode(x_t), xc_t, cval_t, seed=seed)
        model.vision_rq.init_from_data(model.vision_ae.encode(x_v), xc_t, cval_t, seed=seed + 1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device=device).manual_seed(seed)

    history = []
    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_items, generator=gen, device=device)
        ep_rec = 0.0
        ep_vq = 0.0
        steps = 0
        for start in range(0, n_items, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            optimizer.zero_grad()
            out = model(x_t[idx], x_v[idx], xc_t[idx], cval_t[idx])
            if not torch.isfinite(out["loss"]):
                raise FloatingPointError(f"Non-finite U5 loss at epoch {ep}")
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_rec += float(out["rec"].item())
            ep_vq += float(out["vq"].item())
            steps += 1

        if ep % 15 == 0 and ep <= int(epochs * 0.75):
            model.eval()
            with torch.no_grad():
                model.text_rq.revive_dead_codes(model.text_ae.encode(x_t), xc_t, cval_t, seed=seed + ep)
                model.vision_rq.revive_dead_codes(model.vision_ae.encode(x_v), xc_t, cval_t, seed=seed + 1000 + ep)
            model.train()

        if ep in (1, max(1, epochs // 2), epochs):
            history.append({
                "epoch": ep,
                "rec": round(ep_rec / max(1, steps), 5),
                "vq": round(ep_vq / max(1, steps), 5),
                "alpha_T": [round(float(a), 4) for a in model.text_rq.alphas().detach().cpu()],
                "alpha_V": [round(float(a), 4) for a in model.vision_rq.alphas().detach().cpu()],
            })

    model.eval()
    with torch.no_grad():
        z_t = model.text_ae.encode(x_t)
        z_v = model.vision_ae.encode(x_v)
        codes_t, raw_coll_t = disambiguate_u5(z_t, model.text_rq, xc_t, cval_t)
        codes_v, raw_coll_v = disambiguate_u5(z_v, model.vision_rq, xc_t, cval_t)

    output_dir.mkdir(parents=True, exist_ok=True)
    text_index_path = output_dir / f"{dataset}.index_text.json"
    vision_index_path = output_dir / f"{dataset}.index_vision.json"
    export_index_json(codes_t, TEXT_PREFIXES, text_index_path)
    export_index_json(codes_v, VISION_PREFIXES, vision_index_path)
    torch.save(model.state_dict(), output_dir / f"{dataset}.u5_state.pt")

    report = {
        "dataset": dataset,
        "num_items": n_items,
        "num_layers": num_layers,
        "codebook_size": codebook_size,
        "latent_dim": latent_dim,
        "d1_collab_beta": d1_collab_beta,
        "epochs": epochs,
        "seed": seed,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "raw_collision_rate_text": round(raw_coll_t, 5),
        "raw_collision_rate_vision": round(raw_coll_v, 5),
        "alpha_T": [round(float(a), 4) for a in model.text_rq.alphas().detach().cpu()],
        "alpha_V": [round(float(a), 4) for a in model.vision_rq.alphas().detach().cpu()],
        "text_index_path": str(text_index_path),
        "vision_index_path": str(vision_index_path),
        "text_index_sha256": sha256_file(text_index_path),
        "vision_index_sha256": sha256_file(vision_index_path),
        "history": history,
    }
    (output_dir / f"{dataset}.u5_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
