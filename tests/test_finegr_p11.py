"""Comprehensive CPU unit and end-to-end verification tests for FineGR (P11)."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import finegr  # noqa: F401 - installs optional sklearn ABI guard before transformers import
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, T5Config

from finegr.data import (
    DualCatalog,
    FineGRCollator,
    SeqRecDataset,
    build_dual_route_datasets,
    compute_train_item_counts,
    get_all_sid_tokens,
    register_sid_tokens,
)
from finegr.evaluate import evaluate_checkpoint
from finegr.metrics import compute_paired_choice_metrics, expected_all_metrics
from finegr.model import FineGRHead, FineGRT5
from finegr.prototypes import build_svd_prototypes
from finegr.tokenizer import train_u5_tokenizer
from finegr.train import TwoSpeedFineGRTrainer
from finegr.utils import set_seed


def _build_test_tokenizer(codebook_size: int = 8) -> PreTrainedTokenizerFast:
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    register_sid_tokens(tokenizer, codebook_size=codebook_size)
    return tokenizer


def _make_synthetic_dataset(tmp: Path, n_items: int = 48, n_users: int = 24, codebook_size: int = 8):
    rng = np.random.default_rng(1234)
    text_emb = rng.standard_normal((n_items, 32)).astype(np.float32)
    vision_emb = rng.standard_normal((n_items, 24)).astype(np.float32)
    inter = {}
    for u in range(n_users):
        seq_len = int(rng.integers(5, 11))
        inter[str(u)] = [int(x) for x in rng.integers(0, n_items, size=seq_len)]

    text_path = tmp / "Syn.emb-llama-td.npy"
    vis_path = tmp / "Syn.emb-ViT-L-14.npy"
    inter_path = tmp / "Syn.inter.json"
    np.save(text_path, text_emb)
    np.save(vis_path, vision_emb)
    inter_path.write_text(json.dumps(inter), encoding="utf-8")
    return text_path, vis_path, inter_path, text_emb, vision_emb


def test_p11_scoring_parameter_count() -> None:
    """Verify exact FineGR (P11) scoring parameter count matches the locked paper config (626,192)."""
    head = FineGRHead(d_model=128, num_modalities=2, proto_dim=256, depth=4, variant="p11", dropout=0.15)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params == 626_192, f"Expected 626,192 P11 scoring parameters, got {n_params}"


def test_end_to_end_u5_and_p11() -> None:
    set_seed(42)
    codebook_size = 8
    n_items = 48
    proto_dim = 16

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        text_path, vis_path, inter_path, text_emb, vision_emb = _make_synthetic_dataset(
            tmp, n_items=n_items, n_users=24, codebook_size=codebook_size
        )

        # 1. Stage 1: U5 Balanced Spherical RQ-VAE
        u5_dir = tmp / "u5"
        report = train_u5_tokenizer(
            dataset="Syn",
            text_emb_path=text_path,
            vision_emb_path=vis_path,
            inter_json=inter_path,
            output_dir=u5_dir,
            device=torch.device("cpu"),
            epochs=6,
            batch_size=16,
            latent_dim=16,
            hidden_dim=32,
            num_layers=4,
            codebook_size=codebook_size,
            d1_collab_beta=0.30,
            seed=2024,
        )
        assert report["num_items"] == n_items
        text_idx = Path(report["text_index_path"])
        vis_idx = Path(report["vision_index_path"])
        assert text_idx.is_file() and vis_idx.is_file()

        # 2. Soft-whitened SVD prototypes & Prefix Tries
        latents = build_svd_prototypes(text_emb, vision_emb, proto_dim=proto_dim, svd_power=0.5)
        assert latents.shape == (n_items, 2, proto_dim)
        norms = np.linalg.norm(latents, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-5)

        tokenizer = _build_test_tokenizer(codebook_size=codebook_size)
        catalog = DualCatalog(text_idx, vis_idx, tokenizer, codebook_size=codebook_size)
        tries = catalog.build_tries(latents)

        # Verify singleton self-dot equals 1.0 for every leaf node
        for trie in tries:
            leaves = trie.item_child_nodes[:, -1]
            assert (trie.node_subtree_size[leaves] == 1).all()
            assert (trie.node_singleton_item[leaves] == torch.arange(n_items)).all()
            assert torch.allclose(trie.node_singleton_self_dot[leaves], torch.ones((n_items, 2)), atol=1e-5)

        # 3. Stage 2: Build P11 model & verify forward/backward + exact tree probability mass = 1.0
        cfg = T5Config(
            vocab_size=len(tokenizer),
            d_model=32,
            d_kv=16,
            d_ff=64,
            num_layers=2,
            num_decoder_layers=2,
            num_heads=2,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            decoder_start_token_id=tokenizer.pad_token_id,
            use_cache=False,
        )
        model = FineGRT5(cfg)
        model.attach_finegr(tries, variant="p11", dropout=0.15)
        model.config.finegr_svd_power = 0.5

        train_ds = build_dual_route_datasets(inter_path, catalog, split="train", max_his_len=20)
        collator = FineGRCollator(pad_token_id=tokenizer.pad_token_id)
        batch = collator([train_ds[i] for i in range(8)])

        model.train()
        out = model(**batch)
        assert torch.isfinite(out.loss), "Training loss must be finite"
        out.loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

        # Exact catalog probability mass verification (sum_{i in catalog} P(i|H) == 1.0)
        model.eval()
        with torch.no_grad():
            enc_out = model.encode_with_grounding(
                batch["input_ids"][:2], batch["attention_mask"][:2], batch["history_item_ids"][:2]
            )
            hist_ctx = model.finegr.prepare_history_context(
                enc_out.last_hidden_state, batch["history_item_ids"][:2], tries[0].item_latents
            )
            dummy_state = torch.randn(2, 4, cfg.d_model)
            dummy_state_lm = model._scale_for_lm_head(dummy_state)

            def _step_fn(b: int, l: int, parents_l: torch.Tensor) -> torch.Tensor:
                n_p = parents_l.size(0)
                st = dummy_state[b, l].unsqueeze(0).expand(n_p, -1)
                st_lm = dummy_state_lm[b, l].unsqueeze(0).expand(n_p, -1)
                b_mask = torch.tensor([b], dtype=torch.long)
                hctx_b = model.finegr.slice_history_context(hist_ctx, b_mask)
                hctx_rep = model.finegr.expand_history_context(hctx_b, n_p)
                lp, _, _ = model.finegr.step_log_probs(
                    st, st_lm, model.lm_head.weight, tries[0], 0, l, parents_l,
                    log_softmax_dtype=torch.float64, hist_ctx=hctx_rep,
                )
                return lp

            mass_err = tries[0].verify_exact_tree_normalization(_step_fn, batch_size=2)
            assert mass_err < 1e-10, f"Tree probability mass error too large: {mass_err}"

        # 4. Exact analytical Self-Match Exclusion (P11 vs P10) check
        model_p10 = FineGRT5(copy.deepcopy(cfg))
        model_p10.attach_finegr(tries, variant="p10", dropout=0.0)
        model_p10.load_state_dict(model.state_dict(), strict=True)
        model_p10.eval()
        model.eval()

        # Pick a seen history item and test leaf-level scoring at its parent node
        seen_item = int(batch["history_item_ids"][0, 0].item())
        assert seen_item >= 0
        leaf_parent = tries[0].item_parent_nodes[seen_item, 3].unsqueeze(0)
        seen_child_pos = int(tries[0].item_child_pos[seen_item, 3].item())
        with torch.no_grad():
            hctx_0 = model.finegr.slice_history_context(hist_ctx, torch.tensor([0]))
            st0 = dummy_state[0, 3].unsqueeze(0)
            st0_lm = dummy_state_lm[0, 3].unsqueeze(0)
            lp_p11, c_nodes, v_mask = model.finegr.step_log_probs(
                st0, st0_lm, model.lm_head.weight, tries[0], 0, 3, leaf_parent,
                log_softmax_dtype=torch.float64, hist_ctx=hctx_0,
            )
            lp_p10, _, _ = model_p10.finegr.step_log_probs(
                st0, st0_lm, model_p10.lm_head.weight, tries[0], 0, 3, leaf_parent,
                log_softmax_dtype=torch.float64, hist_ctx=hctx_0,
            )
            # If the parent has >1 valid sibling, P11 must strictly lower the seen singleton's probability vs P10
            if int(v_mask.sum().item()) > 1:
                assert lp_p11[0, seen_child_pos].item() < lp_p10[0, seen_child_pos].item(), (
                    "P11 SME must reduce score of seen singleton branch relative to P10"
                )

        # 5. Beam search (cached & uncached) vs score_items_exact parity
        val_ds_t = SeqRecDataset(
            json.loads(inter_path.read_text(encoding="utf-8")).values(),
            catalog, branch="seqrec", split="valid", max_his_len=20,
        )
        v_batch = collator([val_ds_t[i] for i in range(4)])
        items_cached, lp_cached = model.trie_beam_search(
            v_batch["input_ids"], v_batch["attention_mask"],
            branch_idx=0, beams=10, history_item_ids=v_batch["history_item_ids"], use_cache=True,
        )
        items_nocache, lp_nocache = model.trie_beam_search(
            v_batch["input_ids"], v_batch["attention_mask"],
            branch_idx=0, beams=10, history_item_ids=v_batch["history_item_ids"], use_cache=False,
        )
        lp_exact = model.score_items_exact(
            v_batch["input_ids"], v_batch["attention_mask"], items_cached,
            branch_idx=0, history_item_ids=v_batch["history_item_ids"],
        )
        assert torch.equal(items_cached, items_nocache), "Cached and uncached beam search items diverged"
        assert (lp_cached - lp_nocache).abs().max().item() < 1e-5, "Cached vs uncached beam logps diverged"
        assert (lp_cached - lp_exact).abs().max().item() < 1e-5, "Beam logps vs score_items_exact diverged"

        # 6. Save/reload checkpoint & run evaluate_checkpoint end-to-end
        ckpt_dir = tmp / "ckpt_p11"
        ckpt_dir.mkdir()
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        np.save(ckpt_dir / "train_item_counts.npy", compute_train_item_counts(inter_path, n_items))

        eval_args = SimpleNamespace(
            checkpoint=ckpt_dir,
            inter_json=inter_path,
            text_index=text_idx,
            vision_index=vis_idx,
            text_emb=text_path,
            vision_emb=vis_path,
            prototypes_npz=None,
            train_counts_npy=None,
            split="test",
            beams=10,
            fusion_weight=0.5,
            batch_size=8,
            max_his_len=20,
            codebook_size=codebook_size,
            proto_dim=proto_dim,
            svd_power=0.5,
            limit=None,
        )
        res = evaluate_checkpoint(eval_args, torch.device("cpu"))
        assert res["requests"] == 24
        assert res["variant"] == "p11"
        assert 0.0 <= res["NDCG@10"] <= 1.0
        assert 0.0 <= res["Union_Coverage"] <= 1.0


def test_metrics_sanity() -> None:
    scores = np.array([0.9, 0.5, 0.5, 0.1])
    hr1, hr5, ndcg5, hr10, ndcg10 = expected_all_metrics(scores, target_pos=1)
    assert hr1 == 0.0 and hr5 == 1.0 and hr10 == 1.0
    expected_dcg = 0.5 * (1.0 / np.log2(3.0) + 1.0 / np.log2(4.0))
    assert abs(ndcg10 - expected_dcg) < 1e-12

    paired = compute_paired_choice_metrics(np.array([1.0, 1.0, 0.0]), np.array([-1.0, 1.0, 0.0]))
    assert abs(paired["BiAcc"] - (1.0 + 0.5 + 0.5) / 3.0) < 1e-12
    assert abs(paired["BothCorrect"] - 1.0 / 3.0) < 1e-12


if __name__ == "__main__":
    test_p11_scoring_parameter_count()
    test_metrics_sanity()
    test_end_to_end_u5_and_p11()
    print("ALL FINEGR (P11) TESTS PASSED!")
