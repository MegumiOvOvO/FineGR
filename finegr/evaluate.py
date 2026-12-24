"""CLI entrypoint for frozen FineGR (P11) dual-route retrieval evaluation.

Runs Trie-constrained Beam-K search on both text and visual routes, takes the union of
retrieved candidates, recomputes exact full-path log-probabilities on both routes, and
ranks candidates by the probability mixture `w * P_T(i | H_u) + (1 - w) * P_V(i | H_u)`
(default `w = 0.5`). Previously seen items remain eligible (unfiltered RAW protocol).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from .data import (
    BRANCH_TASKS,
    DualCatalog,
    FineGRCollator,
    SeqRecDataset,
    compute_train_item_counts,
    load_interactions,
)
from .metrics import FREQ_BINS, compute_target_macro, expected_all_metrics, freq_bin
from .model import FineGRT5
from .prototypes import load_or_build_item_latents
from .utils import resolve_device


def evaluate_checkpoint(
    args: argparse.Namespace,
    device: torch.device,
    predictions_handle=None,
) -> dict:
    started = perf_counter()
    ckpt = Path(args.checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = FineGRT5.from_pretrained(ckpt).to(device).eval()

    catalog = DualCatalog(
        text_index_path=args.text_index,
        image_index_path=args.vision_index,
        tokenizer=tokenizer,
        codebook_size=args.codebook_size,
    )

    proto_dim = int(getattr(model.config, "finegr_proto_dim", args.proto_dim))
    svd_power = float(getattr(model.config, "finegr_svd_power", args.svd_power))
    item_latents, proto_sha = load_or_build_item_latents(
        prototypes_npz=args.prototypes_npz,
        text_emb_path=args.text_emb,
        vision_emb_path=args.vision_emb,
        proto_dim=proto_dim,
        svd_power=svd_power,
    )
    expected_proto_sha = getattr(model.config, "finegr_prototypes_sha256", None)
    if expected_proto_sha is not None and proto_sha != expected_proto_sha:
        raise ValueError(
            f"Prototype SHA-256 mismatch: built {proto_sha} != checkpoint {expected_proto_sha}"
        )

    tries = catalog.build_tries(item_latents)
    model.bind_tries(tries)

    counts_path = ckpt / "train_item_counts.npy"
    if args.train_counts_npy is not None:
        train_counts = np.load(args.train_counts_npy)
    elif counts_path.is_file():
        train_counts = np.load(counts_path)
    else:
        train_counts = compute_train_item_counts(args.inter_json, catalog.num_items)

    sequences = load_interactions(args.inter_json)
    ds_text = SeqRecDataset(sequences, catalog, branch="seqrec", split=args.split, max_his_len=args.max_his_len)
    ds_vis = SeqRecDataset(sequences, catalog, branch="seqimage", split=args.split, max_his_len=args.max_his_len)
    if len(ds_text) != len(ds_vis):
        raise RuntimeError(f"Branch length mismatch: text={len(ds_text)} vs vision={len(ds_vis)}")

    total_users = len(ds_text)
    limit = min(total_users, args.limit) if args.limit is not None else total_users
    collate = FineGRCollator(pad_token_id=tokenizer.pad_token_id)

    w = float(args.fusion_weight)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"--fusion-weight must be in [0, 1], got {w}")

    targets_all: list[int] = []
    hr1_all, hr5_all, ndcg5_all, hr10_all, ndcg10_all = [], [], [], [], []
    text_ndcg10_all, vis_ndcg10_all = [], []
    union_cov_all, text_cov_all, vis_cov_all = [], [], []

    for start in range(0, limit, args.batch_size):
        end = min(limit, start + args.batch_size)
        batch_size = end - start
        branch_batches = []
        branch_items = []
        branch_scores = []
        targets = None

        for b_idx, ds in enumerate((ds_text, ds_vis)):
            inp = collate([ds[i] for i in range(start, end)])
            if b_idx == 0:
                targets = inp["target_items"].tolist()
            elif inp["target_items"].tolist() != targets:
                raise RuntimeError("Target mismatch between text and vision routes.")

            item_ids, logps = model.trie_beam_search(
                inp["input_ids"].to(device),
                inp["attention_mask"].to(device),
                branch_idx=b_idx,
                beams=args.beams,
                history_item_ids=inp["history_item_ids"].to(device),
                use_cache=True,
            )
            branch_batches.append(inp)
            branch_items.append(item_ids.cpu().numpy())
            branch_scores.append(logps.cpu().numpy())

        unions = [
            list(dict.fromkeys(branch_items[0][i].tolist() + branch_items[1][i].tolist()))
            for i in range(batch_size)
        ]
        max_u = max(len(u) for u in unions)
        cand_tensor = torch.zeros((batch_size, max_u), dtype=torch.long, device=device)
        for i, u_list in enumerate(unions):
            cand_tensor[i, : len(u_list)] = torch.tensor(u_list, dtype=torch.long, device=device)

        comp_lp = []
        for b_idx in (0, 1):
            inp = branch_batches[b_idx]
            lp = model.score_items_exact(
                inp["input_ids"].to(device),
                inp["attention_mask"].to(device),
                cand_tensor,
                branch_idx=b_idx,
                history_item_ids=inp["history_item_ids"].to(device),
            ).cpu().numpy()
            comp_lp.append(lp)

        for i in range(batch_size):
            tgt = int(targets[i])
            u_list = unions[i]
            u_len = len(u_list)
            lp_t = comp_lp[0][i, :u_len]
            lp_v = comp_lp[1][i, :u_len]

            if w == 1.0:
                mix_lp = lp_t
            elif w == 0.0:
                mix_lp = lp_v
            else:
                mix_lp = np.logaddexp(lp_t + math.log(w), lp_v + math.log(1.0 - w))

            t_pos_u = u_list.index(tgt) if tgt in u_list else None
            c_hr1, c_hr5, c_ndcg5, c_hr10, c_ndcg10 = expected_all_metrics(mix_lp, t_pos_u)

            ti_list = branch_items[0][i].tolist()
            vi_list = branch_items[1][i].tolist()
            _, _, _, _, t_ndcg10 = expected_all_metrics(
                branch_scores[0][i], ti_list.index(tgt) if tgt in ti_list else None
            )
            _, _, _, _, v_ndcg10 = expected_all_metrics(
                branch_scores[1][i], vi_list.index(tgt) if tgt in vi_list else None
            )

            targets_all.append(tgt)
            hr1_all.append(c_hr1)
            hr5_all.append(c_hr5)
            ndcg5_all.append(c_ndcg5)
            hr10_all.append(c_hr10)
            ndcg10_all.append(c_ndcg10)
            text_ndcg10_all.append(t_ndcg10)
            vis_ndcg10_all.append(v_ndcg10)
            union_cov_all.append(1.0 if t_pos_u is not None else 0.0)
            text_cov_all.append(1.0 if tgt in ti_list else 0.0)
            vis_cov_all.append(1.0 if tgt in vi_list else 0.0)

            if predictions_handle is not None:
                predictions_handle.write(
                    json.dumps(
                        {
                            "user": start + i,
                            "target": tgt,
                            "union_items": u_list,
                            "logp_text": lp_t.tolist(),
                            "logp_vision": lp_v.tolist(),
                            "hr5": c_hr5,
                            "ndcg5": c_ndcg5,
                            "hr10": c_hr10,
                            "ndcg10": c_ndcg10,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    targets_arr = np.asarray(targets_all, dtype=np.int64)
    hr1_arr = np.asarray(hr1_all, dtype=np.float64)
    hr5_arr = np.asarray(hr5_all, dtype=np.float64)
    ndcg5_arr = np.asarray(ndcg5_all, dtype=np.float64)
    hr10_arr = np.asarray(hr10_all, dtype=np.float64)
    ndcg10_arr = np.asarray(ndcg10_all, dtype=np.float64)
    t_arr = np.asarray(text_ndcg10_all, dtype=np.float64)
    v_arr = np.asarray(vis_ndcg10_all, dtype=np.float64)
    u20_arr = np.asarray(union_cov_all, dtype=np.float64)

    bins_report = {}
    for b_name in FREQ_BINS:
        mask = np.array([freq_bin(int(train_counts[t])) == b_name for t in targets_arr], dtype=bool)
        n_b = int(mask.sum())
        if n_b == 0:
            bins_report[b_name] = {"requests": 0}
        else:
            bins_report[b_name] = {
                "requests": n_b,
                "unique_targets": int(len(np.unique(targets_arr[mask]))),
                "hr10": round(float(hr10_arr[mask].mean()), 6),
                "ndcg10": round(float(ndcg10_arr[mask].mean()), 6),
                "union_coverage": round(float(u20_arr[mask].mean()), 6),
            }

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return {
        "split": args.split,
        "variant": getattr(model.config, "finegr_variant", "p11"),
        "requests": len(targets_arr),
        "beams_per_route": int(args.beams),
        "fusion_weight": w,
        "wall_seconds": round(perf_counter() - started, 2),
        "HR@1": round(float(hr1_arr.mean()), 6),
        "HR@5": round(float(hr5_arr.mean()), 6),
        "NDCG@5": round(float(ndcg5_arr.mean()), 6),
        "HR@10": round(float(hr10_arr.mean()), 6),
        "NDCG@10": round(float(ndcg10_arr.mean()), 6),
        "TargetMacro_NDCG@10": round(compute_target_macro(targets_arr, ndcg10_arr), 6),
        "Union_Coverage": round(float(u20_arr.mean()), 6),
        "Text_Coverage": round(float(np.mean(text_cov_all)), 6),
        "Vision_Coverage": round(float(np.mean(vis_cov_all)), 6),
        "Text_NDCG@10": round(float(t_arr.mean()), 6),
        "Vision_NDCG@10": round(float(v_arr.mean()), 6),
        "by_train_freq_bin": bins_report,
        "catalog_sha256": catalog.hashes,
        "prototypes_sha256": proto_sha,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a frozen FineGR (P11) checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained FineGR checkpoint directory.")
    parser.add_argument("--inter-json", type=Path, required=True, help="Path to <dataset>.inter.json.")
    parser.add_argument("--text-index", type=Path, required=True, help="Path to U5 text SID JSON.")
    parser.add_argument("--vision-index", type=Path, required=True, help="Path to U5 vision SID JSON.")
    parser.add_argument("--text-emb", type=Path, help="Path to raw item text embeddings (.npy).")
    parser.add_argument("--vision-emb", type=Path, help="Path to raw item visual embeddings (.npy).")
    parser.add_argument("--prototypes-npz", type=Path, help="Optional precomputed item_latents (.npz).")
    parser.add_argument("--train-counts-npy", type=Path, help="Optional training item counts (.npy).")
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--beams", type=int, default=20)
    parser.add_argument("--fusion-weight", type=float, default=0.5, help="Text route probability weight w in [0, 1].")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-his-len", type=int, default=20)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--proto-dim", type=int, default=256)
    parser.add_argument("--svd-power", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None, help="Optional user limit for quick smoke evaluation.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, help="Optional JSON path to write summary metrics.")
    parser.add_argument("--predictions", type=Path, help="Optional JSONL path to dump per-user predictions.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    if args.predictions is not None:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("w", encoding="utf-8") as handle:
            result = evaluate_checkpoint(args, device, predictions_handle=handle)
    else:
        result = evaluate_checkpoint(args, device, predictions_handle=None)

    payload = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
