"""CLI entrypoint for Stage 1: U5 Balanced Spherical Residual Quantization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .tokenizer import train_u5_tokenizer
from .utils import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 (U5): Train Balanced Spherical RQ-VAE with D1 collaborative alignment."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name (e.g., Games, Arts, Instruments).")
    parser.add_argument("--text-emb", type=Path, required=True, help="Path to item text embeddings (.npy).")
    parser.add_argument("--vision-emb", type=Path, required=True, help="Path to item visual embeddings (.npy).")
    parser.add_argument("--inter-json", type=Path, required=True, help="Path to user interactions (.inter.json).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for SID indices & report.")
    parser.add_argument("--device", default="auto", help="PyTorch device ('auto', 'cuda:0', 'cpu').")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--d1-collab-beta", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=2024)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = resolve_device(args.device)
    report = train_u5_tokenizer(
        dataset=args.dataset,
        text_emb_path=args.text_emb,
        vision_emb_path=args.vision_emb,
        inter_json=args.inter_json,
        output_dir=args.output_dir,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        codebook_size=args.codebook_size,
        d1_collab_beta=args.d1_collab_beta,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
