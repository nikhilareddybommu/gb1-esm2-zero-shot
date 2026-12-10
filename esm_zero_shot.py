"""
esm_zero_shot.py
-----------------
Zero-shot variant effect scoring with an ESM-2 protein language model, using
the "wild-type marginal" method from:

Meier J, Rao R, Verkuil R, Liu J, Sercu T, Rives A. "Language models enable
zero-shot prediction of the effects of mutations on protein function."
NeurIPS 2021. https://arxiv.org/abs/2106.09553

Idea: ESM-2 is trained only to predict masked amino acids from sequence
context (it has never seen a fitness label). For a given position, mask it
in the WILD-TYPE sequence and read off the model's predicted log-probability
for every amino acid at that position. A variant's predicted effect is:

    score = sum over mutated positions of [ log P(mutant AA) - log P(WT AA) ]

A positive score means the model thinks the mutation is at least as
"natural"/tolerated as WT at that position; very negative scores predict
destabilizing / loss-of-function mutations. No training on the GB1 fitness
data happens anywhere in this file -- that's what makes it zero-shot, and
why a nonzero correlation with real fitness values is a meaningful result.

Because the GB1 library only varies 4 positions, we only need ONE forward
pass per masked position (not one per variant), so this runs in seconds even
on CPU with a small ESM-2 checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer


@dataclass
class MaskedPositionLogProbs:
    """Per-position log-probabilities over the tokenizer vocabulary."""

    position_to_logprobs: dict  # {0-indexed seq position: tensor[vocab_size]}


class EsmZeroShotScorer:
    def __init__(self, model_name: str = "facebook/esm2_t12_35M_UR50D", device: str | None = None):
        """
        model_name: any ESM-2 checkpoint on the Hugging Face Hub, e.g.
            facebook/esm2_t6_8M_UR50D     (8M params,  fastest, least accurate)
            facebook/esm2_t12_35M_UR50D   (35M params, good CPU-friendly default)
            facebook/esm2_t30_150M_UR50D  (150M params)
            facebook/esm2_t33_650M_UR50D  (650M params, the size used in most papers)
        Downloading weights requires normal internet access to huggingface.co.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def masked_logprobs_at_positions(self, wt_sequence: str, positions: list[int]) -> MaskedPositionLogProbs:
        """
        For each 0-indexed position in `positions`, mask that single position
        in the WT sequence and record the model's log-probability over the
        vocabulary at that position. One forward pass per position.
        """
        mask_id = self.tokenizer.mask_token_id
        position_to_logprobs = {}

        for pos in positions:
            chars = list(wt_sequence)
            # Tokenizer adds a leading <cls> token, so sequence position `pos`
            # lands at token index `pos + 1`.
            encoded = self.tokenizer(wt_sequence, return_tensors="pt")
            input_ids = encoded["input_ids"].to(self.device)
            token_pos = pos + 1
            original_token = input_ids[0, token_pos].item()
            input_ids[0, token_pos] = mask_id

            logits = self.model(input_ids=input_ids, attention_mask=encoded["attention_mask"].to(self.device)).logits
            logprobs = F.log_softmax(logits[0, token_pos], dim=-1).cpu()
            position_to_logprobs[pos] = logprobs

        return MaskedPositionLogProbs(position_to_logprobs)

    def score_variant(self, mutations: list[tuple[int, str, str]], masked_logprobs: MaskedPositionLogProbs) -> float:
        """
        mutations: list of (position, wt_aa, mut_aa) for ONE variant.
        Returns the zero-shot score (sum of log-likelihood ratios).
        Returns 0.0 for the wild type (no mutations).
        """
        total = 0.0
        for pos, wt_aa, mut_aa in mutations:
            logprobs = masked_logprobs.position_to_logprobs[pos]
            wt_id = self.tokenizer.convert_tokens_to_ids(wt_aa)
            mut_id = self.tokenizer.convert_tokens_to_ids(mut_aa)
            total += (logprobs[mut_id] - logprobs[wt_id]).item()
        return total
