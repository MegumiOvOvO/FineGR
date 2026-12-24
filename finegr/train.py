"""CLI entrypoint for Stage 2: FineGR (P11) Dual-Route Generator Training.

Default hyperparameters reproduce the locked FineGR (P11) paper recipe:
  - Variant: `p11` (LM + S + H with singleton Self-Match Exclusion R)
  - Prototypes: 256-dim soft-whitened SVD (`svd_power=0.5`)
  - Dual-route pure 2-task training (`seqrec, seqimage`), early stopping on dual-route validation loss
  - Two-speed AdamW: backbone LR = 4e-4, scoring head LR = 1.2e-4, weight decay = 0.02
  - Cosine schedule with 4% warmup, dropout = 0.15, epochs = 45, patience = 10, max_his_len = 20
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    EarlyStoppingCallback,
    T5Config,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from .data import (
    DualCatalog,
    FineGRCollator,
    build_dual_route_datasets,
    compute_train_item_counts,
    register_sid_tokens,
)
from .model import FineGRT5, VARIANTS
from .prototypes import load_or_build_item_latents
from .utils import resolve_device, set_seed, sha256_array


class FiniteGradientCheck(TrainerCallback):
    """Fail fast if any non-finite gradient norm is observed."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        norm = (logs or {}).get("grad_norm")
        if norm is not None and not torch.isfinite(torch.as_tensor(norm)):
            raise FloatingPointError(f"Non-finite gradient norm at step {state.global_step}")


class TwoSpeedFineGRTrainer(Trainer):
    """Trainer using separate learning rates for the T5 backbone and FineGR scoring modules."""

    def __init__(self, *args, scoring_lr: float = 1.2e-4, scoring_weight_decay: float = 0.02, **kwargs):
        self.scoring_lr = float(scoring_lr)
        self.scoring_weight_decay = float(scoring_weight_decay)
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None:
            backbone_decay, backbone_no_decay = [], []
            head_decay, head_no_decay = [], []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                can_decay = param.ndim >= 2 and "bias" not in name and "norm" not in name
                if name.startswith("finegr."):
                    is_proj = name.startswith((
                        "finegr.hist_proj",
                        "finegr.q_projs.",
                        "finegr.intent_q_proj.",
                        "finegr.intent_k_proj.",
                        "finegr.intent_gate.",
                    ))
                    (head_decay if can_decay and is_proj else head_no_decay).append(param)
                else:
                    (backbone_decay if can_decay else backbone_no_decay).append(param)

            lr = self.args.learning_rate
            wd = self.args.weight_decay
            s_lr = self.scoring_lr if self.scoring_lr > 0 else lr
            s_wd = self.scoring_weight_decay if self.scoring_weight_decay >= 0 else wd
            optimizer_cls, kwargs = self.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(
                [
                    {"params": backbone_decay, "lr": lr, "weight_decay": wd},
                    {"params": backbone_no_decay, "lr": lr, "weight_decay": 0.0},
                    {"params": head_decay, "lr": s_lr, "weight_decay": s_wd},
                    {"params": head_no_decay, "lr": s_lr, "weight_decay": 0.0},
                ],
                **kwargs,
            )
        return self.optimizer


def _eval_strategy_kwarg() -> str:
    params = inspect.signature(TrainingArguments.__init__).parameters
    return "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"


def train(args: argparse.Namespace) -> dict:
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()) and args.resume_from_checkpoint is None:
        raise FileExistsError(f"Output directory already exists and is non-empty: {output}")

    device = resolve_device(args.device)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model, model_max_length=512)
    register_sid_tokens(tokenizer, codebook_size=args.codebook_size)

    catalog = DualCatalog(
        text_index_path=args.text_index,
        image_index_path=args.vision_index,
        tokenizer=tokenizer,
        codebook_size=args.codebook_size,
    )
    train_counts = compute_train_item_counts(args.inter_json, catalog.num_items)

    item_latents, proto_sha = load_or_build_item_latents(
        prototypes_npz=args.prototypes_npz,
        text_emb_path=args.text_emb,
        vision_emb_path=args.vision_emb,
        proto_dim=args.proto_dim,
        svd_power=args.svd_power,
    )
    tries = catalog.build_tries(item_latents)

    config = T5Config.from_pretrained(args.pretrained_model)
    config.use_cache = False
    model = FineGRT5.from_pretrained(args.pretrained_model, config=config)
    model.resize_token_embeddings(len(tokenizer))
    model.config.finegr_catalog_sha256 = catalog.hashes
    model.config.finegr_prototypes_sha256 = proto_sha
    model.config.finegr_svd_power = float(args.svd_power)
    model.config.finegr_max_his_len = int(args.max_his_len)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 17)
        model.attach_finegr(
            tries=tries,
            variant=args.variant,
            dropout=args.dropout,
            use_input_grounding=not args.no_input_grounding,
            disable_seq_proto=args.disable_seq_proto,
        )

    train_set = build_dual_route_datasets(args.inter_json, catalog, split="train", max_his_len=args.max_his_len)
    valid_set = build_dual_route_datasets(args.inter_json, catalog, split="valid", max_his_len=args.max_his_len)
    collator = FineGRCollator(pad_token_id=tokenizer.pad_token_id)

    named_params = list(model.named_parameters())
    total_params = sum(p.numel() for _, p in named_params)
    head_params = sum(p.numel() for n, p in named_params if n.startswith("finegr."))

    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "train_item_counts.npy", train_counts)
    init_meta = {
        "variant": args.variant,
        "disable_seq_proto": bool(args.disable_seq_proto),
        "proto_dim": int(item_latents.shape[-1]),
        "svd_power": float(args.svd_power),
        "max_his_len": int(args.max_his_len),
        "dropout": float(args.dropout),
        "backbone_lr": float(args.learning_rate),
        "scoring_lr": float(args.scoring_lr),
        "weight_decay": float(args.weight_decay),
        "seed": int(args.seed),
        "train_examples": len(train_set),
        "valid_examples": len(valid_set),
        "catalog_sha256": catalog.hashes,
        "prototypes_sha256": proto_sha,
        "train_counts_sha256": sha256_array(train_counts),
        "total_parameters": total_params,
        "scoring_parameters": head_params,
    }
    if args.resume_from_checkpoint is None:
        (output / "initialization.json").write_text(json.dumps(init_meta, indent=2), encoding="utf-8")

    train_kwargs = {
        "output_dir": str(output),
        "seed": args.seed,
        "use_cpu": device.type == "cpu",
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "warmup_ratio": args.warmup_ratio,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "lr_scheduler_type": "cosine",
        "num_train_epochs": args.epochs,
        "bf16": bool(args.bf16 and device.type == "cuda"),
        "fp16": bool(args.fp16 and device.type == "cuda"),
        "logging_steps": args.logging_steps,
        _eval_strategy_kwarg(): "epoch",
        "save_strategy": "epoch",
        "eval_delay": 1,
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "report_to": [],
        "remove_unused_columns": False,
        "dataloader_num_workers": args.num_workers,
    }
    fit_args = TrainingArguments(**train_kwargs)

    callbacks: list[TrainerCallback] = [FiniteGradientCheck()] if not fit_args.fp16 else []
    if args.patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience))

    trainer = TwoSpeedFineGRTrainer(
        model=model,
        args=fit_args,
        train_dataset=train_set,
        eval_dataset=valid_set,
        data_collator=collator,
        callbacks=callbacks,
        scoring_lr=args.scoring_lr,
        scoring_weight_decay=args.scoring_weight_decay,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model()
    tokenizer.save_pretrained(output)

    logs = [row for row in trainer.state.log_history if "eval_loss" in row]
    selected = min(logs, key=lambda row: row["eval_loss"]) if logs else None
    report = {
        "variant": args.variant,
        "updates": trainer.state.global_step,
        "epochs": trainer.state.epoch,
        "best_eval_loss": trainer.state.best_metric,
        "selected": selected,
        "catalog_sha256": catalog.hashes,
        "prototypes_sha256": proto_sha,
    }
    (output / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2: Train FineGR (P11) dual-route generator.")
    parser.add_argument("--inter-json", type=Path, required=True, help="Path to <dataset>.inter.json.")
    parser.add_argument("--text-index", type=Path, required=True, help="Path to U5 text SID JSON.")
    parser.add_argument("--vision-index", type=Path, required=True, help="Path to U5 vision SID JSON.")
    parser.add_argument("--text-emb", type=Path, help="Path to raw item text embeddings (.npy).")
    parser.add_argument("--vision-emb", type=Path, help="Path to raw item visual embeddings (.npy).")
    parser.add_argument("--prototypes-npz", type=Path, help="Optional precomputed item_latents (.npz).")
    parser.add_argument("--pretrained-model", required=True, help="Path or HF ID of pretrained T5 backbone.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save checkpoint and reports.")
    parser.add_argument("--variant", choices=VARIANTS, default="p11", help="FineGR scoring variant (default: p11).")
    parser.add_argument("--disable-seq-proto", action="store_true", help="Ablate sequence-to-prototype term S.")
    parser.add_argument("--no-input-grounding", action="store_true", help="Disable encoder multimodal input grounding.")
    parser.add_argument("--proto-dim", type=int, default=256)
    parser.add_argument("--svd-power", type=float, default=0.5)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--max-his-len", type=int, default=20)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--scoring-lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--scoring-weight-decay", type=float, default=0.02)
    parser.add_argument("--warmup-ratio", type=float, default=0.04)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = train(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
