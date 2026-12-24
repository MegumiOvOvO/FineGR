"""Self-contained DualCatalog, Leave-One-Out SeqRecDataset, and FineGRCollator.

Data format matches standard Amazon sequential benchmarks (MQL4GRec / TIGER convention):
  - `<dataset>.inter.json`: `{ "<user_id>": [item_0, item_1, ..., item_{L-1}], ... }`
      * train: sliding prefixes from `seq[:-2]` (for i = 1..len-1, history = seq[:i][-max_his_len:], target = seq[i])
      * valid: history = `seq[:-2][-max_his_len:]`, target = `seq[-2]`
      * test:  history = `seq[:-1][-max_his_len:]`, target = `seq[-1]`
  - `<dataset>.index_text.json`:   `{ "<item_id>": ["<a_k>", "<b_k>", "<c_k>", "<d_k>"], ... }`
  - `<dataset>.index_vision.json`: `{ "<item_id>": ["<A_k>", "<B_k>", "<C_k>", "<D_k>"], ... }`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset

from .tokenizer import TEXT_PREFIXES, VISION_PREFIXES
from .trie import BranchTrieModule, build_branch_trie


BRANCH_TASKS = ("seqrec", "seqimage")
BRANCH_TO_IDX = {"seqrec": 0, "seqimage": 1}
PREFIXES_BY_BRANCH = {"seqrec": TEXT_PREFIXES, "seqimage": VISION_PREFIXES}


def parse_slot_code(token_str: str) -> int:
    """Parse '<a_25>' or '<D_128>' into integer slot index."""
    return int(token_str.strip("<>").split("_")[1])


def get_all_sid_tokens(codebook_size: int = 256) -> list[str]:
    """Return all 2 * 4 * codebook_size semantic ID tokens in deterministic order."""
    tokens = []
    for prefixes in (TEXT_PREFIXES, VISION_PREFIXES):
        for pref in prefixes:
            tokens.extend(f"<{pref}_{k}>" for k in range(codebook_size))
    return tokens


def register_sid_tokens(tokenizer, codebook_size: int = 256) -> int:
    """Add all text and vision SID tokens to a HuggingFace tokenizer if not already present."""
    return int(tokenizer.add_tokens(get_all_sid_tokens(codebook_size)))


class DualCatalog:
    """Loads Text & Vision 4-token SID indices and builds vectorized FineGR prefix trees."""

    def __init__(
        self,
        text_index_path: Path,
        image_index_path: Path,
        tokenizer,
        codebook_size: int = 256,
    ):
        self.paths = {"seqrec": Path(text_index_path), "seqimage": Path(image_index_path)}
        self.codebook_size = int(codebook_size)
        self.eos = tokenizer.eos_token_id
        self.hashes: dict[str, str] = {}
        self.token_strings: dict[str, list[list[str]]] = {}
        self.vocab_ids: dict[str, np.ndarray] = {}
        self.slot_codes: dict[str, np.ndarray] = {}
        self.slot_token_ids: dict[str, np.ndarray] = {}
        self.reverse: dict[str, dict[tuple[int, ...], int]] = {}

        typed_tokens: set[int] = set()
        for branch in BRANCH_TASKS:
            path = self.paths[branch]
            raw = path.read_bytes()
            self.hashes[branch] = hashlib.sha256(raw).hexdigest()
            rows = json.loads(raw)
            if set(rows) != set(map(str, range(len(rows)))):
                raise ValueError(f"{path} must use contiguous zero-based string item IDs")
            code_strs = [rows[str(i)] for i in range(len(rows))]
            if not code_strs or any(len(c) != 4 for c in code_strs):
                raise ValueError(f"{path} must assign exactly 4 tokens per item")

            ids = [tuple(tokenizer.convert_tokens_to_ids(c)) for c in code_strs]
            invalid = {tokenizer.unk_token_id, tokenizer.pad_token_id, self.eos}
            if any(invalid.intersection(row) for row in ids):
                raise ValueError(f"{path} contains a token missing from tokenizer; call register_sid_tokens first.")
            reverse = {sid: item for item, sid in enumerate(ids)}
            if len(reverse) != len(ids):
                raise ValueError(f"{path} contains duplicate 4-token SIDs")
            for slot in zip(*ids):
                slot_set = set(slot)
                if typed_tokens & slot_set:
                    raise ValueError(f"{path} reuses a token across modalities or depths")
                typed_tokens.update(slot_set)

            slot_arr = np.array([[parse_slot_code(tok) for tok in row] for row in code_strs], dtype=np.int64)
            slot_vocab = np.zeros((4, self.codebook_size), dtype=np.int64)
            for l, pref in enumerate(PREFIXES_BY_BRANCH[branch]):
                tok_list = [f"<{pref}_{k}>" for k in range(self.codebook_size)]
                slot_vocab[l] = tokenizer.convert_tokens_to_ids(tok_list)
                if (slot_vocab[l] == tokenizer.unk_token_id).any():
                    raise ValueError(f"Tokenizer missing slot tokens for <{pref}_*>")

            self.token_strings[branch] = code_strs
            self.vocab_ids[branch] = np.asarray(ids, dtype=np.int64)
            self.slot_codes[branch] = slot_arr
            self.slot_token_ids[branch] = slot_vocab
            self.reverse[branch] = reverse

        if len(self.vocab_ids["seqrec"]) != len(self.vocab_ids["seqimage"]):
            raise ValueError("Text and vision catalogs differ in item count")
        self.num_items = len(self.vocab_ids["seqrec"])

    def build_tries(self, item_latents: np.ndarray) -> tuple[BranchTrieModule, BranchTrieModule]:
        """Construct device-ready `(text_trie, vision_trie)` modules with multimodal branch prototypes."""
        text_arrays = build_branch_trie(
            codes=self.slot_codes["seqrec"],
            item_latents=item_latents,
            codebook_size=self.codebook_size,
        )
        vision_arrays = build_branch_trie(
            codes=self.slot_codes["seqimage"],
            item_latents=item_latents,
            codebook_size=self.codebook_size,
        )
        return (
            BranchTrieModule(text_arrays, self.slot_token_ids["seqrec"]),
            BranchTrieModule(vision_arrays, self.slot_token_ids["seqimage"]),
        )


def load_interactions(inter_json: Path) -> list[list[int]]:
    """Load chronological user interaction sequences in deterministic user order."""
    raw = json.loads(Path(inter_json).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        keys = sorted(raw.keys(), key=lambda k: (int(k) if str(k).isdigit() else float("inf"), str(k)))
        return [[int(x) for x in raw[k]] for k in keys]
    return [[int(x) for x in seq] for seq in raw]


def compute_train_item_counts(inter_json: Path, num_items: int) -> np.ndarray:
    """Count training target frequencies strictly from `seq[1:-2]` (zero valid/test leakage)."""
    counts = np.zeros(num_items, dtype=np.int64)
    for seq in load_interactions(inter_json):
        for iid in seq[1:-2]:
            counts[iid] += 1
    return counts


class SeqRecDataset(Dataset):
    """Single-route sequential recommendation dataset returning token IDs directly (fast & exact)."""

    def __init__(
        self,
        sequences: list[list[int]],
        catalog: DualCatalog,
        branch: str,
        split: str = "train",
        max_his_len: int = 20,
    ):
        if branch not in BRANCH_TO_IDX:
            raise ValueError(f"Unknown branch '{branch}'; expected one of {BRANCH_TASKS}")
        if split not in ("train", "valid", "test"):
            raise ValueError(f"Unknown split '{split}'; expected 'train', 'valid', or 'test'")

        self.branch = branch
        self.branch_idx = BRANCH_TO_IDX[branch]
        self.split = split
        self.max_his_len = int(max_his_len)
        self.vocab_ids = catalog.vocab_ids[branch]  # (N_items, 4)
        self.eos_id = int(catalog.eos)

        self.samples: list[tuple[list[int], int]] = []
        for seq in sequences:
            if len(seq) < 3:
                continue
            if split == "train":
                train_seq = seq[:-2]
                for idx in range(1, len(train_seq)):
                    hist = train_seq[max(0, idx - self.max_his_len) : idx]
                    self.samples.append((hist, train_seq[idx]))
            elif split == "valid":
                hist = seq[:-2][-self.max_his_len :]
                self.samples.append((hist, seq[-2]))
            else:
                hist = seq[:-1][-self.max_his_len :]
                self.samples.append((hist, seq[-1]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        hist_items, target_item = self.samples[index]
        # Flatten 4-token SIDs for every history item, followed by EOS
        in_tokens = self.vocab_ids[hist_items].reshape(-1).tolist()
        hist_pos_items = [iid for iid in hist_items for _ in range(4)]
        in_tokens.append(self.eos_id)
        hist_pos_items.append(-1)

        lbl_tokens = self.vocab_ids[target_item].tolist() + [self.eos_id]
        return {
            "input_ids": in_tokens,
            "labels": lbl_tokens,
            "branch_id": self.branch_idx,
            "target_item": int(target_item),
            "history_item_ids": hist_pos_items,
        }


def build_dual_route_datasets(
    inter_json: Path,
    catalog: DualCatalog,
    split: str,
    max_his_len: int = 20,
) -> ConcatDataset:
    """Build combined `(seqrec, seqimage)` dataset for training or dual-route validation."""
    sequences = load_interactions(inter_json)
    return ConcatDataset([
        SeqRecDataset(sequences, catalog, branch="seqrec", split=split, max_his_len=max_his_len),
        SeqRecDataset(sequences, catalog, branch="seqimage", split=split, max_his_len=max_his_len),
    ])


class FineGRCollator:
    """Pads variable-length SID histories and attaches FineGR batch metadata."""

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        batch_size = len(examples)
        max_in = max(len(ex["input_ids"]) for ex in examples)
        max_lbl = max(len(ex["labels"]) for ex in examples)

        input_ids = torch.full((batch_size, max_in), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_in), dtype=torch.long)
        history_item_ids = torch.full((batch_size, max_in), -1, dtype=torch.long)
        labels = torch.full((batch_size, max_lbl), -100, dtype=torch.long)
        branch_ids = torch.empty((batch_size,), dtype=torch.long)
        target_items = torch.empty((batch_size,), dtype=torch.long)

        for i, ex in enumerate(examples):
            in_len = len(ex["input_ids"])
            lbl_len = len(ex["labels"])
            input_ids[i, :in_len] = torch.tensor(ex["input_ids"], dtype=torch.long)
            attention_mask[i, :in_len] = 1
            history_item_ids[i, :in_len] = torch.tensor(ex["history_item_ids"], dtype=torch.long)
            labels[i, :lbl_len] = torch.tensor(ex["labels"], dtype=torch.long)
            branch_ids[i] = ex["branch_id"]
            target_items[i] = ex["target_item"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "branch_ids": branch_ids,
            "target_items": target_items,
            "history_item_ids": history_item_ids,
        }
