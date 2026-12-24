"""Stage 2 (P11): FineGR Prefix-Conditioned Personalized Decoder on T5.

Implements the exact FineGR (P11) scoring rule over valid prefix-tree children:
    z_c = z_c^{LM} + z_c^{seq} + z_c^{hist}
where:
    z_c^{LM}   = <h^{LM}, w_c>
    z_c^{seq}  = sum_m <W^{seq}_{r,l,m} h_q, p_{c,m}(pi)>
    z_c^{hist} = sum_m gamma_{r,l,m} ( <q^{hist}_m, p_{c,m}(pi)> - delta_{c,m} )
    q^{hist}_m = sum_{j=1}^n A_{j,m} v_{i_j,m}
    delta_{c,m}= sum_{j: I_r(pi, c) = {i_j}} A_{j,m} <v_{i_j,m}, p_{c,m}(pi)>   (Self-Match Exclusion)

Supported variants (matching paper ablations):
  - `p11` (default): Full FineGR (LM + S + H with singleton Self-Match Exclusion R).
  - `p10`:           Direct history matching without Self-Match Exclusion (LM + S + H).
  - `p9`:            Sequence-to-prototype matching only, no direct history attention (LM + S).
  - `disable_seq_proto=True`: Ablates z_c^{seq} (S off) while preserving parameter layout.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import T5ForConditionalGeneration, T5Model
from transformers.modeling_outputs import Seq2SeqLMOutput

from .trie import BranchTrieModule


VARIANTS = ("p11", "p10", "p9")
BRANCH_NAMES = ("seqrec", "seqimage")


def _reorder_past_key_values(past_key_values, gather_idx: torch.Tensor):
    """Reorder decoder KV caches across Transformers 4.38+ and 4.50+ cache APIs."""
    if hasattr(past_key_values, "batch_select_indices"):
        past_key_values.batch_select_indices(gather_idx)
        return past_key_values
    if hasattr(past_key_values, "reorder_cache"):
        past_key_values.reorder_cache(gather_idx)
        return past_key_values
    return tuple(
        tuple(t.index_select(0, gather_idx) for t in layer_past)
        for layer_past in past_key_values
    )


class FineGRHead(nn.Module):
    """Multimodal history grounding, prefix-conditioned history attention, and valid-sibling head."""

    def __init__(
        self,
        d_model: int,
        num_modalities: int = 2,
        proto_dim: int = 256,
        depth: int = 4,
        variant: str = "p11",
        dropout: float = 0.15,
        use_input_grounding: bool = True,
        disable_seq_proto: bool = False,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown FineGR variant '{variant}'; expected one of {VARIANTS}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        if variant in ("p11", "p10") and d_model % num_modalities != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_modalities ({num_modalities}) for {variant}"
            )

        self.d_model = int(d_model)
        self.num_modalities = int(num_modalities)
        self.proto_dim = int(proto_dim)
        self.depth = int(depth)
        self.variant = str(variant)
        self.dropout = float(dropout)
        self.use_input_grounding = bool(use_input_grounding)
        self.disable_seq_proto = bool(disable_seq_proto)

        self.hist_dropout = nn.Dropout(p=self.dropout) if self.dropout > 0.0 else nn.Identity()
        self.query_dropout = nn.Dropout(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

        # Encoder-side multimodal history grounding: W_in [v_{i,T}; v_{i,V}] (zero-initialized)
        if self.use_input_grounding:
            self.hist_proj = nn.Linear(self.num_modalities * self.proto_dim, self.d_model, bias=False)
            nn.init.zeros_(self.hist_proj.weight)
        else:
            self.hist_proj = None

        # Route- and depth-specific sequence-to-prototype projections W^{seq}_{r,l,m}
        self.query_norm = nn.LayerNorm(self.d_model)
        self.q_projs = nn.ModuleList([
            nn.Linear(self.d_model, self.num_modalities * self.proto_dim, bias=False)
            for _ in range(2 * self.depth)
        ])
        for proj in self.q_projs:
            nn.init.normal_(proj.weight, std=0.02)

        # Modality-specific prefix-conditioned history attention (H) + softplus gate (gamma)
        if self.variant in ("p11", "p10"):
            self.intent_k_norm = nn.LayerNorm(self.d_model)
            self.intent_k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            self.intent_q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
            self.intent_depth_emb = nn.Parameter(torch.zeros(2, self.depth, self.d_model))
            self.intent_gate = nn.Linear(self.d_model, 2 * self.depth * self.num_modalities)
            nn.init.normal_(self.intent_k_proj.weight, std=0.02)
            nn.init.normal_(self.intent_q_proj.weight, std=0.02)
            nn.init.zeros_(self.intent_gate.weight)
            nn.init.constant_(self.intent_gate.bias, math.log(math.expm1(1.0)))
        else:
            self.intent_k_norm = None
            self.intent_k_proj = None
            self.intent_q_proj = None
            self.intent_depth_emb = None
            self.intent_gate = None

    def ground_history_embeddings(
        self,
        token_embeds: torch.Tensor,
        history_item_ids: Optional[torch.Tensor],
        item_latents: torch.Tensor,
    ) -> torch.Tensor:
        """Augment encoder SID token embeddings with W_in [v_{i,T}; v_{i,V}]."""
        if not self.use_input_grounding or self.hist_proj is None or history_item_ids is None:
            return token_embeds
        valid = history_item_ids.ge(0)
        if not valid.any():
            return token_embeds
        safe_ids = history_item_ids.clamp_min(0)
        lat = item_latents[safe_ids].flatten(-2, -1).to(self.hist_proj.weight.dtype)
        delta = self.hist_dropout(self.hist_proj(lat)).masked_fill(~valid.unsqueeze(-1), 0.0)
        return token_embeds + delta.to(token_embeds.dtype)

    @staticmethod
    def extract_history_items(history_item_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract per-slot history item IDs (B, H) and boolean mask (B, H) from 4-token SID input."""
        batch_size = history_item_ids.size(0)
        device = history_item_ids.device
        valid = history_item_ids.ge(0)
        vc = valid.long().cumsum(dim=1)
        counts = valid.long().sum(dim=1) // 4
        max_h = max(1, int(counts.max().item()))
        item_idx = ((vc - 1).clamp_min(0) // 4).clamp_max(max_h - 1)
        tok_cnt = torch.zeros((batch_size, max_h), dtype=torch.float32, device=device)
        tok_cnt.scatter_add_(1, item_idx, valid.float())
        item_mask = tok_cnt > 0.5
        first_tok = valid & ((vc % 4) == 1)
        item_ids = torch.zeros((batch_size, max_h), dtype=torch.long, device=device)
        item_ids.scatter_add_(1, item_idx, history_item_ids.clamp_min(0) * first_tok.long())
        return item_ids, item_mask

    def prepare_history_context(
        self,
        enc_hidden: torch.Tensor,
        history_item_ids: Optional[torch.Tensor],
        item_latents: torch.Tensor,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Precompute per-item encoder attention keys, multimodal latents, mask, and item IDs."""
        if self.variant not in ("p11", "p10") or history_item_ids is None:
            return None
        batch_size, _, d_m = enc_hidden.shape
        device = enc_hidden.device
        item_ids, item_mask = self.extract_history_items(history_item_ids)
        max_h = item_ids.size(1)

        hist_latents = item_latents[item_ids].float()  # (B, H, M, D)
        hist_latents = hist_latents * item_mask.float().unsqueeze(-1).unsqueeze(-1)
        num_mod = self.num_modalities

        valid = history_item_ids.ge(0)
        vc = valid.long().cumsum(dim=1)
        item_idx = ((vc - 1).clamp_min(0) // 4).clamp_max(max_h - 1)
        enc_f = enc_hidden.float() * valid.float().unsqueeze(-1)
        item_enc = torch.zeros((batch_size, max_h, d_m), dtype=torch.float32, device=device)
        item_enc.scatter_add_(1, item_idx.unsqueeze(-1).expand(-1, -1, d_m), enc_f)
        tok_cnt = torch.zeros((batch_size, max_h), dtype=torch.float32, device=device)
        tok_cnt.scatter_add_(1, item_idx, valid.float())
        item_enc = item_enc / tok_cnt.clamp_min(1.0).unsqueeze(-1)

        d_head = self.d_model // num_mod
        k_in = self.intent_k_norm(item_enc)
        hist_keys = self.intent_k_proj(k_in).view(batch_size, max_h, num_mod, d_head)
        return hist_keys, hist_latents, item_mask, item_ids

    @staticmethod
    def expand_history_context(
        hist_ctx: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        repeats: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if hist_ctx is None:
            return None
        hist_keys, hist_latents, item_mask, item_ids = hist_ctx
        batch_size = item_mask.size(0)
        return (
            hist_keys.unsqueeze(1).expand(-1, repeats, -1, -1, -1).reshape(batch_size * repeats, *hist_keys.shape[1:]),
            hist_latents.unsqueeze(1).expand(-1, repeats, -1, -1, -1).reshape(batch_size * repeats, *hist_latents.shape[1:]),
            item_mask.unsqueeze(1).expand(-1, repeats, -1).reshape(batch_size * repeats, -1),
            item_ids.unsqueeze(1).expand(-1, repeats, -1).reshape(batch_size * repeats, -1),
        )

    @staticmethod
    def slice_history_context(
        hist_ctx: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        mask: torch.Tensor,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if hist_ctx is None:
            return None
        hist_keys, hist_latents, item_mask, item_ids = hist_ctx
        return hist_keys[mask], hist_latents[mask], item_mask[mask], item_ids[mask]

    def step_log_probs(
        self,
        state: torch.Tensor,
        state_lm: torch.Tensor,
        lm_head_weight: torch.Tensor,
        trie: BranchTrieModule,
        branch_idx: int,
        step: int,
        parent_nodes: torch.Tensor,
        log_softmax_dtype: torch.dtype = torch.float32,
        hist_ctx: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact valid-sibling log-probabilities for a batch of parent nodes at depth `step`."""
        child_nodes, _, valid_mask, vocab_ids = trie.lookup_parent_rows(parent_nodes, step)
        safe_children = child_nodes.clamp_min(0)
        batch_size = child_nodes.size(0)
        num_mod, proto_dim = self.num_modalities, self.proto_dim

        proto_sib = trie.node_proto_cum[safe_children].float()  # (B, W, M, D)
        h_norm = self.query_norm(state.float())
        h_q = self.query_dropout(h_norm)

        q_total = self.q_projs[branch_idx * self.depth + step](h_q).view(batch_size, num_mod, proto_dim)
        if self.disable_seq_proto:
            q_total = torch.zeros_like(q_total)

        self_excl = None
        if self.variant in ("p11", "p10") and hist_ctx is not None:
            hist_keys, hist_latents, item_mask, hist_item_ids = hist_ctx
            d_head = self.d_model // num_mod
            q_in = h_q + self.intent_depth_emb[branch_idx, step].float().unsqueeze(0)
            q_att = self.intent_q_proj(q_in).view(batch_size, num_mod, d_head)
            att_logits = torch.einsum("bmd,bhmd->bhm", q_att, hist_keys) * (d_head ** -0.5)
            has_hist = item_mask.any(dim=1)
            att_logits = att_logits.masked_fill(~item_mask.unsqueeze(-1), -1e9)
            alpha = F.softmax(att_logits, dim=1) * has_hist.float().view(batch_size, 1, 1)  # (B, H, M)
            q_hist = torch.einsum("bhm,bhmd->bmd", alpha, hist_latents)
            gamma = F.softplus(
                self.intent_gate(h_q).view(batch_size, 2, self.depth, num_mod)[:, branch_idx, step, :]
            )  # (B, M)
            q_total = q_total + gamma.unsqueeze(-1) * q_hist

            if self.variant == "p11":
                cand_single = trie.node_singleton_item[safe_children]  # (B, W)
                is_self = (
                    (cand_single.unsqueeze(1) == hist_item_ids.unsqueeze(2))
                    & item_mask.unsqueeze(2)
                    & (cand_single.unsqueeze(1) >= 0)
                    & valid_mask.unsqueeze(1)
                )
                if is_self.any():
                    alpha_self = torch.einsum("bhm,bhw->bwm", alpha, is_self.float())  # (B, W, M)
                    self_dot = trie.node_singleton_self_dot[safe_children].float()     # (B, W, M)
                    self_excl = (gamma.unsqueeze(1) * alpha_self * self_dot).sum(dim=-1)  # (B, W)

        z_proto = torch.einsum("bmd,bwmd->bw", q_total, proto_sib)
        if self_excl is not None:
            z_proto = z_proto - self_excl

        lm_w = lm_head_weight[vocab_ids].float()
        z_lm = torch.einsum("bd,bwd->bw", state_lm.float(), lm_w)
        logits = (z_proto + z_lm).to(log_softmax_dtype).masked_fill(~valid_mask, -torch.inf)
        return F.log_softmax(logits, dim=-1), child_nodes, valid_mask


class FineGRT5(T5ForConditionalGeneration):
    """Shared T5 backbone equipped with FineGR (P11) prefix-conditioned personalized decoding."""

    def __init__(self, config):
        super().__init__(config)
        # Keep static Trie buffers outside state_dict so checkpoints stay lightweight and portable.
        self._finegr_tries: Optional[tuple[BranchTrieModule, BranchTrieModule]] = None
        if getattr(config, "finegr_enabled", False):
            self.finegr = FineGRHead(
                d_model=config.d_model,
                num_modalities=int(getattr(config, "finegr_num_modalities", 2)),
                proto_dim=int(getattr(config, "finegr_proto_dim", 256)),
                depth=int(getattr(config, "finegr_depth", 4)),
                variant=str(getattr(config, "finegr_variant", "p11")),
                dropout=float(getattr(config, "finegr_dropout", 0.15)),
                use_input_grounding=bool(getattr(config, "finegr_use_input_grounding", True)),
                disable_seq_proto=bool(getattr(config, "finegr_disable_seq_proto", False)),
            )

    def attach_finegr(
        self,
        tries: tuple[BranchTrieModule, BranchTrieModule],
        *,
        variant: str = "p11",
        dropout: float = 0.15,
        use_input_grounding: bool = True,
        disable_seq_proto: bool = False,
    ) -> None:
        """Attach FineGRHead and prefix tries to a T5 checkpoint."""
        self.config.finegr_enabled = True
        self.config.finegr_variant = str(variant)
        self.config.finegr_num_modalities = tries[0].num_modalities
        self.config.finegr_proto_dim = tries[0].proto_dim
        self.config.finegr_depth = tries[0].depth
        self.config.finegr_dropout = float(dropout)
        self.config.finegr_use_input_grounding = bool(use_input_grounding)
        self.config.finegr_disable_seq_proto = bool(disable_seq_proto)

        self.bind_tries(tries)
        if not hasattr(self, "finegr"):
            self.finegr = FineGRHead(
                d_model=self.config.d_model,
                num_modalities=tries[0].num_modalities,
                proto_dim=tries[0].proto_dim,
                depth=tries[0].depth,
                variant=variant,
                dropout=dropout,
                use_input_grounding=use_input_grounding,
                disable_seq_proto=disable_seq_proto,
            ).to(self.shared.weight.device)

    def bind_tries(self, tries: tuple[BranchTrieModule, BranchTrieModule]) -> None:
        """Bind (text_trie, vision_trie) modules to the model's active device."""
        device = self.shared.weight.device
        self._finegr_tries = (tries[0].to(device), tries[1].to(device))

    def _require_tries(self) -> tuple[BranchTrieModule, BranchTrieModule]:
        if self._finegr_tries is None:
            raise RuntimeError("FineGR tries are not attached; call attach_finegr(...) or bind_tries(...) first.")
        device = self.shared.weight.device
        if self._finegr_tries[0].node_depth.device != device:
            self._finegr_tries = (self._finegr_tries[0].to(device), self._finegr_tries[1].to(device))
        return self._finegr_tries

    def _scale_for_lm_head(self, state: torch.Tensor) -> torch.Tensor:
        if self.config.tie_word_embeddings:
            return state * (self.model_dim ** -0.5)
        return state

    def encode_with_grounding(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        history_item_ids: Optional[torch.Tensor] = None,
    ):
        embeds = self.shared(input_ids)
        if hasattr(self, "finegr") and history_item_ids is not None:
            tries = self._require_tries()
            embeds = self.finegr.ground_history_embeddings(embeds, history_item_ids, tries[0].item_latents)
        return self.encoder(inputs_embeds=embeds, attention_mask=attention_mask, return_dict=True)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        head_mask=None,
        decoder_head_mask=None,
        cross_attn_head_mask=None,
        encoder_outputs=None,
        past_key_values=None,
        inputs_embeds=None,
        decoder_inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        branch_ids: Optional[torch.Tensor] = None,
        target_items: Optional[torch.Tensor] = None,
        history_item_ids: Optional[torch.Tensor] = None,
    ):
        if not hasattr(self, "finegr"):
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                head_mask=head_mask,
                decoder_head_mask=decoder_head_mask,
                cross_attn_head_mask=cross_attn_head_mask,
                encoder_outputs=encoder_outputs,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                decoder_inputs_embeds=decoder_inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        tries = self._require_tries()
        if encoder_outputs is None and inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.shared(input_ids)
            if history_item_ids is not None:
                inputs_embeds = self.finegr.ground_history_embeddings(
                    inputs_embeds, history_item_ids, tries[0].item_latents
                )
            input_ids = None

        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self._shift_right(labels)

        output = T5Model.forward(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            head_mask=head_mask,
            decoder_head_mask=decoder_head_mask,
            cross_attn_head_mask=cross_attn_head_mask,
            encoder_outputs=encoder_outputs,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        state = output.last_hidden_state
        state_lm = self._scale_for_lm_head(state)
        hist_ctx = self.finegr.prepare_history_context(
            output.encoder_last_hidden_state, history_item_ids, tries[0].item_latents
        )

        loss = None
        logits = None
        if labels is not None:
            if branch_ids is None or target_items is None:
                raise ValueError("FineGRT5.forward requires branch_ids and target_items when labels are provided.")
            per_example_losses = []
            for b_idx in (0, 1):
                mask_b = branch_ids == b_idx
                if not mask_b.any():
                    continue
                trie = tries[b_idx]
                t_items = target_items[mask_b]
                st_b = state[mask_b]
                st_lm_b = state_lm[mask_b]
                hctx_b = self.finegr.slice_history_context(hist_ctx, mask_b)
                row_loss = torch.zeros(t_items.size(0), dtype=torch.float32, device=state.device)
                for l in range(self.finegr.depth):
                    parent_nodes = trie.item_parent_nodes[t_items, l]
                    true_pos = trie.item_child_pos[t_items, l]
                    step_lp, _, _ = self.finegr.step_log_probs(
                        st_b[:, l],
                        st_lm_b[:, l],
                        self.lm_head.weight,
                        trie,
                        b_idx,
                        l,
                        parent_nodes,
                        hist_ctx=hctx_b,
                    )
                    row_loss = row_loss - step_lp.gather(1, true_pos.unsqueeze(-1)).squeeze(-1)
                per_example_losses.append(row_loss / float(self.finegr.depth))

            if per_example_losses:
                loss = torch.cat(per_example_losses, dim=0).mean()
        else:
            logits = self.lm_head(state_lm)

        use_return_dict = self.config.use_return_dict if return_dict is None else return_dict
        if not use_return_dict:
            values = (logits,) + output.to_tuple()[1:]
            return values if loss is None else (loss,) + values
        return Seq2SeqLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=output.past_key_values,
            decoder_hidden_states=output.decoder_hidden_states,
            decoder_attentions=output.decoder_attentions,
            cross_attentions=output.cross_attentions,
            encoder_last_hidden_state=output.encoder_last_hidden_state,
            encoder_hidden_states=output.encoder_hidden_states,
            encoder_attentions=output.encoder_attentions,
        )

    @torch.inference_mode()
    def score_items_exact(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_items: torch.Tensor,
        branch_idx: int,
        history_item_ids: Optional[torch.Tensor] = None,
        chunk_size: int = 64,
    ) -> torch.Tensor:
        """Compute exact Trie-normalized path log-probabilities log P_r(i | H_u) for candidate items (B, C)."""
        tries = self._require_tries()
        trie = tries[branch_idx]
        batch_size, num_cands = candidate_items.shape
        device = input_ids.device

        encoder_out = self.encode_with_grounding(input_ids, attention_mask, history_item_ids)
        enc_hidden = encoder_out.last_hidden_state
        hist_ctx = self.finegr.prepare_history_context(enc_hidden, history_item_ids, tries[0].item_latents)
        bos = int(self.config.decoder_start_token_id)

        out_scores = torch.empty((batch_size, num_cands), dtype=torch.float64, device=device)
        for c_start in range(0, num_cands, chunk_size):
            c_end = min(num_cands, c_start + chunk_size)
            c_sub = candidate_items[:, c_start:c_end]
            k_cur = c_sub.size(1)
            flat_items = c_sub.reshape(-1)

            slot_codes = trie.item_slot_codes[flat_items]
            tok_ids = torch.stack(
                [trie.slot_token_ids[l][slot_codes[:, l]] for l in range(trie.depth)],
                dim=-1,
            )
            bos_col = torch.full((batch_size * k_cur, 1), bos, dtype=torch.long, device=device)
            dec_in = torch.cat([bos_col, tok_ids[:, :-1]], dim=-1)

            enc_rep = enc_hidden.unsqueeze(1).expand(-1, k_cur, -1, -1).reshape(batch_size * k_cur, enc_hidden.size(1), -1)
            att_rep = attention_mask.unsqueeze(1).expand(-1, k_cur, -1).reshape(batch_size * k_cur, attention_mask.size(1))
            hctx_rep = self.finegr.expand_history_context(hist_ctx, k_cur)

            dec_out = self.decoder(
                input_ids=dec_in,
                encoder_hidden_states=enc_rep,
                encoder_attention_mask=att_rep,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            dec_lm = self._scale_for_lm_head(dec_out)

            total_lp = torch.zeros(batch_size * k_cur, dtype=torch.float64, device=device)
            for l in range(trie.depth):
                parent_nodes = trie.item_parent_nodes[flat_items, l]
                true_pos = trie.item_child_pos[flat_items, l]
                step_lp, _, _ = self.finegr.step_log_probs(
                    dec_out[:, l],
                    dec_lm[:, l],
                    self.lm_head.weight,
                    trie,
                    branch_idx,
                    l,
                    parent_nodes,
                    log_softmax_dtype=torch.float64,
                    hist_ctx=hctx_rep,
                )
                total_lp = total_lp + step_lp.gather(1, true_pos.unsqueeze(-1)).squeeze(-1)

            out_scores[:, c_start:c_end] = total_lp.view(batch_size, k_cur)
        return out_scores

    @torch.inference_mode()
    def trie_beam_search(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        branch_idx: int,
        beams: int = 20,
        history_item_ids: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Trie-constrained beam search returning top-B items and exact path log-probabilities."""
        tries = self._require_tries()
        trie = tries[branch_idx]
        batch_size = input_ids.size(0)
        device = input_ids.device
        bos = int(self.config.decoder_start_token_id)

        encoder_out = self.encode_with_grounding(input_ids, attention_mask, history_item_ids)
        enc_hidden = encoder_out.last_hidden_state
        hist_ctx = self.finegr.prepare_history_context(enc_hidden, history_item_ids, tries[0].item_latents)

        cur_k = 1
        nodes = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        mass = torch.zeros((batch_size, 1), dtype=torch.float64, device=device)
        dec_tokens = torch.full((batch_size, 1, 1), bos, dtype=torch.long, device=device)
        past_key_values = None

        for l in range(trie.depth):
            enc_rep = enc_hidden.unsqueeze(1).expand(-1, cur_k, -1, -1).reshape(batch_size * cur_k, enc_hidden.size(1), -1)
            att_rep = attention_mask.unsqueeze(1).expand(-1, cur_k, -1).reshape(batch_size * cur_k, attention_mask.size(1))
            hctx_rep = self.finegr.expand_history_context(hist_ctx, cur_k)

            if use_cache:
                step_in = dec_tokens[:, :, -1:].reshape(batch_size * cur_k, 1)
                dec_out = self.decoder(
                    input_ids=step_in,
                    encoder_hidden_states=enc_rep,
                    encoder_attention_mask=att_rep,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                state_l = dec_out.last_hidden_state[:, -1]
                past_key_values = dec_out.past_key_values
            else:
                dec_out = self.decoder(
                    input_ids=dec_tokens.reshape(batch_size * cur_k, -1),
                    encoder_hidden_states=enc_rep,
                    encoder_attention_mask=att_rep,
                    use_cache=False,
                    return_dict=True,
                )
                state_l = dec_out.last_hidden_state[:, -1]

            state_lm_l = self._scale_for_lm_head(state_l)
            flat_parents = nodes.reshape(-1)
            step_lp, child_nodes, _ = self.finegr.step_log_probs(
                state_l,
                state_lm_l,
                self.lm_head.weight,
                trie,
                branch_idx,
                l,
                flat_parents,
                log_softmax_dtype=torch.float64,
                hist_ctx=hctx_rep,
            )
            _, _, _, vocab_ids = trie.lookup_parent_rows(flat_parents, l)

            width = step_lp.size(1)
            joint = (mass.unsqueeze(-1) + step_lp.view(batch_size, cur_k, width)).view(batch_size, cur_k * width)
            next_k = min(beams, cur_k * width)
            order = torch.argsort(joint, dim=1, descending=True, stable=True)[:, :next_k]
            mass = joint.gather(1, order)

            parent_beam = torch.div(order, width, rounding_mode="floor")
            nodes = child_nodes.view(batch_size, cur_k * width).gather(1, order).clamp_min(0)
            chosen_vocab = vocab_ids.view(batch_size, cur_k * width).gather(1, order)

            prev_tokens = dec_tokens.gather(1, parent_beam.unsqueeze(-1).expand(-1, -1, dec_tokens.size(-1)))
            dec_tokens = torch.cat([prev_tokens, chosen_vocab.unsqueeze(-1)], dim=-1)

            if use_cache and past_key_values is not None and l + 1 < trie.depth:
                base_off = (torch.arange(batch_size, device=device) * cur_k).unsqueeze(-1)
                gather_idx = (base_off + parent_beam).reshape(-1)
                past_key_values = _reorder_past_key_values(past_key_values, gather_idx)

            cur_k = next_k

        item_ids = trie.node_leaf_item[nodes]
        if not torch.isfinite(mass).all() or (item_ids < 0).any():
            raise RuntimeError("Trie beam search produced an invalid leaf or non-finite score.")
        return item_ids, mass
