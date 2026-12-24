"""Vectorized Prefix Trie with Multimodal Branch Prototypes and Singleton Metadata.

Each node in the prefix tree represents a branch (prefix + next token) and stores:
  - `node_proto_cum`: unit-normalized mean of text and visual item vectors in its subtree.
  - `node_subtree_size`: exact number of catalog items under the branch.
  - `node_singleton_item`: unique item ID when |I(node)| == 1, otherwise -1.
  - `node_singleton_self_dot`: exact <v_{i,m}, p_{node,m}> for singleton branches, enabling
    zero-overhead exact Self-Match Exclusion (SME) during training and inference.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .utils import l2_normalize_np


@dataclass
class BranchTrieArrays:
    num_items: int
    depth: int
    codebook_size: int
    num_modalities: int
    proto_dim: int
    num_nodes: int
    depth_parent_ids: list[np.ndarray]
    depth_padded_children: list[np.ndarray]
    depth_padded_codes: list[np.ndarray]
    depth_valid_mask: list[np.ndarray]
    depth_local_parent_of_node: np.ndarray
    node_depth: np.ndarray
    node_proto_cum: np.ndarray
    node_leaf_item: np.ndarray
    item_parent_nodes: np.ndarray
    item_child_nodes: np.ndarray
    item_child_pos: np.ndarray
    item_slot_codes: np.ndarray
    item_latents: np.ndarray


def build_branch_trie(
    codes: np.ndarray,
    item_latents: np.ndarray,
    codebook_size: int = 256,
) -> BranchTrieArrays:
    """Build a static vectorized prefix tree with normalized multimodal branch prototypes.

    Args:
        codes: (N_items, L) unique integer SID codes in [0, codebook_size).
        item_latents: (N_items, M, D) static multimodal item vectors.
        codebook_size: Codebook size K per level (default 256).
    """
    codes = np.asarray(codes, dtype=np.int64)
    item_latents = np.asarray(item_latents, dtype=np.float32)

    if codes.ndim != 2:
        raise ValueError(f"Expected 2D codes (N, L), got shape {codes.shape}")
    num_items, depth = codes.shape
    if item_latents.ndim != 3 or item_latents.shape[0] != num_items:
        raise ValueError(f"Expected item_latents ({num_items}, M, D), got shape {item_latents.shape}")
    if codes.min() < 0 or codes.max() >= codebook_size:
        raise ValueError(f"Codes out of valid range [0, {codebook_size})")

    seen_tuples = {tuple(row.tolist()) for row in codes}
    if len(seen_tuples) != num_items:
        raise ValueError(f"Catalog SIDs must be unique: {len(seen_tuples)} unique vs {num_items} items")

    num_modalities, proto_dim = item_latents.shape[1], item_latents.shape[2]
    latents_norm = l2_normalize_np(item_latents)

    prefix_to_node: dict[tuple[int, ...], int] = {(): 0}
    node_depth_list = [0]
    node_items: dict[int, list[int]] = defaultdict(list)
    node_items[0] = list(range(num_items))
    parent_to_children: dict[int, dict[int, int]] = defaultdict(dict)

    item_parent_nodes = np.zeros((num_items, depth), dtype=np.int64)
    item_child_nodes = np.zeros((num_items, depth), dtype=np.int64)

    for l in range(depth):
        for iid in range(num_items):
            pref = tuple(int(x) for x in codes[iid, :l])
            code = int(codes[iid, l])
            child_pref = pref + (code,)
            p_node = prefix_to_node[pref]
            if child_pref not in prefix_to_node:
                c_node = len(node_depth_list)
                prefix_to_node[child_pref] = c_node
                node_depth_list.append(l + 1)
                parent_to_children[p_node][code] = c_node
            else:
                c_node = prefix_to_node[child_pref]
            node_items[c_node].append(iid)
            item_parent_nodes[iid, l] = p_node
            item_child_nodes[iid, l] = c_node

    num_nodes = len(node_depth_list)
    node_depth = np.asarray(node_depth_list, dtype=np.int64)
    node_leaf_item = np.full(num_nodes, -1, dtype=np.int64)
    node_raw_mean = np.zeros((num_nodes, num_modalities, proto_dim), dtype=np.float32)

    for nid in range(num_nodes):
        iids = node_items[nid]
        node_raw_mean[nid] = latents_norm[iids].mean(axis=0)
        if node_depth[nid] == depth:
            if len(iids) != 1:
                raise RuntimeError(f"Expected singleton leaf at node {nid}, got {len(iids)} items")
            node_leaf_item[nid] = iids[0]

    node_proto_cum = l2_normalize_np(node_raw_mean)

    depth_parent_ids: list[np.ndarray] = []
    depth_padded_children: list[np.ndarray] = []
    depth_padded_codes: list[np.ndarray] = []
    depth_valid_mask: list[np.ndarray] = []
    depth_local_parent_of_node = np.full(num_nodes, -1, dtype=np.int64)
    child_pos_lookup: dict[tuple[int, int], int] = {}

    for l in range(depth):
        parents_l = sorted(nid for nid in parent_to_children.keys() if node_depth[nid] == l)
        max_w = max(len(parent_to_children[p]) for p in parents_l)
        pad_children = np.full((len(parents_l), max_w), -1, dtype=np.int64)
        pad_codes = np.zeros((len(parents_l), max_w), dtype=np.int64)
        valid_mask = np.zeros((len(parents_l), max_w), dtype=bool)
        for local_idx, p_node in enumerate(parents_l):
            depth_local_parent_of_node[p_node] = local_idx
            sorted_kids = sorted(parent_to_children[p_node].items(), key=lambda kv: kv[0])
            for pos_k, (code, c_node) in enumerate(sorted_kids):
                pad_children[local_idx, pos_k] = c_node
                pad_codes[local_idx, pos_k] = code
                valid_mask[local_idx, pos_k] = True
                child_pos_lookup[(p_node, code)] = pos_k
        depth_parent_ids.append(np.asarray(parents_l, dtype=np.int64))
        depth_padded_children.append(pad_children)
        depth_padded_codes.append(pad_codes)
        depth_valid_mask.append(valid_mask)

    item_child_pos = np.zeros((num_items, depth), dtype=np.int64)
    for iid in range(num_items):
        for l in range(depth):
            item_child_pos[iid, l] = child_pos_lookup[(int(item_parent_nodes[iid, l]), int(codes[iid, l]))]

    return BranchTrieArrays(
        num_items=num_items,
        depth=depth,
        codebook_size=codebook_size,
        num_modalities=num_modalities,
        proto_dim=proto_dim,
        num_nodes=num_nodes,
        depth_parent_ids=depth_parent_ids,
        depth_padded_children=depth_padded_children,
        depth_padded_codes=depth_padded_codes,
        depth_valid_mask=depth_valid_mask,
        depth_local_parent_of_node=depth_local_parent_of_node,
        node_depth=node_depth,
        node_proto_cum=node_proto_cum,
        node_leaf_item=node_leaf_item,
        item_parent_nodes=item_parent_nodes,
        item_child_nodes=item_child_nodes,
        item_child_pos=item_child_pos,
        item_slot_codes=codes,
        item_latents=latents_norm,
    )


class BranchTrieModule(nn.Module):
    """Device-resident tensor buffer module for one route's vectorized prefix tree."""

    def __init__(self, arrays: BranchTrieArrays, slot_token_ids: np.ndarray | torch.Tensor):
        super().__init__()
        self.num_items = arrays.num_items
        self.depth = arrays.depth
        self.codebook_size = arrays.codebook_size
        self.num_modalities = arrays.num_modalities
        self.proto_dim = arrays.proto_dim
        self.num_nodes = arrays.num_nodes

        self.register_buffer("slot_token_ids", torch.as_tensor(slot_token_ids, dtype=torch.long))
        self.register_buffer("local_parent_of_node", torch.from_numpy(arrays.depth_local_parent_of_node))
        self.register_buffer("node_depth", torch.from_numpy(arrays.node_depth))
        self.register_buffer("node_proto_cum", torch.from_numpy(arrays.node_proto_cum))
        self.register_buffer("node_leaf_item", torch.from_numpy(arrays.node_leaf_item))
        self.register_buffer("item_parent_nodes", torch.from_numpy(arrays.item_parent_nodes))
        self.register_buffer("item_child_nodes", torch.from_numpy(arrays.item_child_nodes))
        self.register_buffer("item_child_pos", torch.from_numpy(arrays.item_child_pos))
        self.register_buffer("item_slot_codes", torch.from_numpy(arrays.item_slot_codes))
        self.register_buffer("item_latents", torch.from_numpy(arrays.item_latents))

        # Precompute exact subtree sizes, singleton item IDs (-1 if |I(node)| != 1),
        # and exact singleton self-dot <v_{i,m}, p_{node,m}> for zero-overhead SME.
        subtree_size = torch.zeros(self.num_nodes, dtype=torch.long)
        item_sum = torch.zeros(self.num_nodes, dtype=torch.long)
        item_arange = torch.arange(self.num_items, dtype=torch.long)
        for l_idx in range(self.depth):
            nodes_l = self.item_child_nodes[:, l_idx]
            subtree_size.scatter_add_(0, nodes_l, torch.ones_like(nodes_l))
            item_sum.scatter_add_(0, nodes_l, item_arange)
        singleton_item = torch.where(subtree_size == 1, item_sum, torch.full_like(item_sum, -1))
        safe_s = singleton_item.clamp_min(0)
        self_dot = (self.item_latents[safe_s] * self.node_proto_cum).sum(dim=-1)
        self_dot = torch.where((singleton_item >= 0).unsqueeze(-1), self_dot, torch.zeros_like(self_dot))

        self.register_buffer("node_subtree_size", subtree_size)
        self.register_buffer("node_singleton_item", singleton_item)
        self.register_buffer("node_singleton_self_dot", self_dot)

        for l in range(self.depth):
            self.register_buffer(f"padded_children_{l}", torch.from_numpy(arrays.depth_padded_children[l]))
            self.register_buffer(f"padded_codes_{l}", torch.from_numpy(arrays.depth_padded_codes[l]))
            self.register_buffer(f"valid_mask_{l}", torch.from_numpy(arrays.depth_valid_mask[l]))
            tok_ids_l = self.slot_token_ids[l][torch.from_numpy(arrays.depth_padded_codes[l])]
            self.register_buffer(f"padded_vocab_ids_{l}", tok_ids_l)

    def depth_buffers(self, step: int):
        return (
            getattr(self, f"padded_children_{step}"),
            getattr(self, f"padded_codes_{step}"),
            getattr(self, f"valid_mask_{step}"),
            getattr(self, f"padded_vocab_ids_{step}"),
        )

    def lookup_parent_rows(self, parent_nodes: torch.Tensor, step: int):
        """Vectorized lookup of valid children, slot codes, mask, and vocab IDs for a batch of parents."""
        local_idx = self.local_parent_of_node[parent_nodes]
        if (local_idx < 0).any():
            raise ValueError(f"Invalid parent node passed for depth {step}")
        padded_children, padded_codes, valid_mask, padded_vocab_ids = self.depth_buffers(step)
        return (
            padded_children[local_idx],
            padded_codes[local_idx],
            valid_mask[local_idx],
            padded_vocab_ids[local_idx],
        )

    def verify_exact_tree_normalization(self, step_log_probs_fn, batch_size: int = 2) -> float:
        """Exhaustively sum exp(log P(i)) over all catalog items to verify exact probability mass = 1."""
        device = self.node_depth.device
        masses = []
        for b in range(batch_size):
            node_logp = torch.full((self.num_nodes,), -torch.inf, dtype=torch.float64, device=device)
            node_logp[0] = 0.0
            for l in range(self.depth):
                padded_children, _, valid_mask, _ = self.depth_buffers(l)
                parents_l = torch.nonzero(self.node_depth == l, as_tuple=False).squeeze(-1)
                order = torch.argsort(self.local_parent_of_node[parents_l])
                parents_l = parents_l[order]
                step_lp = step_log_probs_fn(b, l, parents_l).double()
                child_lp = node_logp[parents_l].unsqueeze(-1) + step_lp
                node_logp[padded_children[valid_mask]] = child_lp[valid_mask]
            leaf_nodes = self.item_child_nodes[:, -1]
            total_mass = torch.exp(node_logp[leaf_nodes]).sum().item()
            masses.append(abs(total_mass - 1.0))
        return max(masses)
