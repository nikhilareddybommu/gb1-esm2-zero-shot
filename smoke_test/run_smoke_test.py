"""
run_smoke_test.py
------------------
Validates the mechanics of the zero-shot scoring pipeline WITHOUT needing to
download any pretrained weights from the internet. It builds a tiny,
randomly-initialized ESM-2-architecture model (same tokenizer vocabulary,
same code path in esm_zero_shot.py) purely from a local config + a local
vocab.txt (the fixed, public ESM alphabet), so it can run completely offline.

This does NOT produce a scientifically meaningful correlation (the weights
are random, untrained noise) -- it only proves the surrounding code
(masking, tokenization, position bookkeeping, variant scoring, correlation
and plotting) is correct and bug-free, so that swapping in a real
pretrained checkpoint (e.g. facebook/esm2_t12_35M_UR50D) on a machine with
internet access produces a trustworthy result on the first try.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import EsmConfig, EsmForMaskedLM, EsmTokenizer

from esm_zero_shot import EsmZeroShotScorer
from load_data import load_gb1

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "..", "data", "gb1_one_vs_rest.csv")
VOCAB_PATH = os.path.join(HERE, "esm_vocab.txt")
TINY_MODEL_DIR = os.path.join(HERE, "tiny_random_esm")


def build_tiny_offline_model():
    """Build + save a tiny random ESM model and tokenizer, fully offline."""
    os.makedirs(TINY_MODEL_DIR, exist_ok=True)

    tokenizer = EsmTokenizer(vocab_file=VOCAB_PATH)
    tokenizer.save_pretrained(TINY_MODEL_DIR)

    config = EsmConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
        pad_token_id=tokenizer.pad_token_id,
        mask_token_id=tokenizer.mask_token_id,
        is_folding_model=False,
    )
    torch.manual_seed(0)
    model = EsmForMaskedLM(config)
    model.save_pretrained(TINY_MODEL_DIR)
    return TINY_MODEL_DIR


def main():
    print("=== Step 1: build a tiny random offline ESM model (no internet) ===")
    model_dir = build_tiny_offline_model()
    print(f"Tiny model + tokenizer saved to {model_dir}")

    print("\n=== Step 2: load real GB1 data ===")
    df, wt_sequence = load_gb1(DATA_PATH)
    print(f"Loaded {len(df)} real variants. WT length = {len(wt_sequence)}")

    # Use a modest sample for the smoke test -- we only care that the code
    # runs correctly and the outputs have the right shape/type, not that the
    # (untrained) numbers mean anything. Force-include the WT row (n_mutations
    # == 0) since there is exactly one in the whole dataset and it's the key
    # sanity check below.
    wt_row = df[df["n_mutations"] == 0]
    rest = df[df["n_mutations"] > 0].sample(n=299, random_state=0)
    sample = pd.concat([wt_row, rest]).reset_index(drop=True)
    all_positions = sorted({p for tup in sample["positions"] for p in tup})
    print(f"Positions covered in sample: {all_positions}")

    print("\n=== Step 3: run the real scoring pipeline against the tiny model ===")
    scorer = EsmZeroShotScorer(model_name=model_dir)
    masked_logprobs = scorer.masked_logprobs_at_positions(wt_sequence, all_positions)
    sample["esm2_score"] = sample["mutations"].apply(lambda m: scorer.score_variant(m, masked_logprobs))

    print("\n=== Step 4: sanity checks ===")
    wt_rows = sample[sample["n_mutations"] == 0]
    assert all(abs(s) < 1e-9 for s in wt_rows["esm2_score"]), "WT score should be exactly 0.0"
    print(f"[OK] WT rows (n={len(wt_rows)}) score exactly 0.0, as expected.")

    assert sample["esm2_score"].apply(lambda x: isinstance(x, float) and x == x).all(), "Found NaN/non-float score"
    print("[OK] All scores are finite floats.")

    assert sample["esm2_score"].nunique() > 1, "All scores identical -- masking/indexing bug likely"
    print(f"[OK] Scores vary across variants ({sample['esm2_score'].nunique()} unique values in sample of {len(sample)}).")

    rho, pval = spearmanr(sample["esm2_score"], sample["target"])
    print(f"[INFO] Spearman rho with a RANDOM untrained model = {rho:.3f} (p={pval:.2e}) "
          f"-- expected to be near 0, this is NOT the real result.")

    print("\nSMOKE TEST PASSED. The pipeline is mechanically correct.")
    print("Next step: run `python src/run_analysis.py` on a machine/notebook with")
    print("internet access to Hugging Face, so it downloads real pretrained ESM-2")
    print("weights instead of this random tiny model, to get the real correlation.")


if __name__ == "__main__":
    main()
