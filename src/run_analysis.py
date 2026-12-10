"""
run_analysis.py
----------------
End-to-end: load the real GB1 fitness dataset, score every variant with a
zero-shot ESM-2 language model, and measure how well the model's untrained
predictions correlate with the real experimental fitness values.

Usage:
    python src/run_analysis.py \
        --data data/gb1_one_vs_rest.csv \
        --model facebook/esm2_t12_35M_UR50D \
        --out results/

Requires internet access to huggingface.co the first time a model is used
(weights are cached locally after that). On a machine/notebook without
internet access to the Hub, use smoke_test/run_smoke_test.py instead to
verify the pipeline logic with a tiny randomly-initialized model.
"""

from __future__ import annotations

import argparse
import os

import matplotlib
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from esm_zero_shot import EsmZeroShotScorer
from load_data import load_gb1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/gb1_one_vs_rest.csv")
    parser.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--out", default="results")
    parser.add_argument("--max-variants", type=int, default=None,
                         help="Optional cap on number of variants scored, for a quick trial run.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"Loading data from {args.data} ...")
    df, wt_sequence = load_gb1(args.data)
    if args.max_variants:
        df = df.sample(n=min(args.max_variants, len(df)), random_state=0).reset_index(drop=True)
    print(f"Scoring {len(df)} variants.")

    all_positions = sorted({p for tup in df["positions"] for p in tup})
    print(f"Mutated positions in this dataset (0-indexed): {all_positions}")

    print(f"Loading {args.model} ...")
    scorer = EsmZeroShotScorer(model_name=args.model)

    print("Running masked-marginal forward passes (one per mutated position)...")
    masked_logprobs = scorer.masked_logprobs_at_positions(wt_sequence, all_positions)

    print("Scoring every variant (no additional model forward passes needed)...")
    df["esm2_score"] = df["mutations"].apply(lambda m: scorer.score_variant(m, masked_logprobs))

    rho, pval = spearmanr(df["esm2_score"], df["target"])
    print(f"\nSpearman correlation (ESM-2 zero-shot score vs. real fitness): "
          f"rho = {rho:.3f}, p = {pval:.2e}, n = {len(df)}")

    # Save scored table
    out_csv = os.path.join(args.out, "gb1_esm2_scores.csv")
    df.drop(columns=["mutations"]).to_csv(out_csv, index=False)
    print(f"Saved scored variants to {out_csv}")

    # Save a correlation plot
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df["esm2_score"], df["target"], s=4, alpha=0.25, linewidths=0)
    ax.set_xlabel("ESM-2 zero-shot score (no training on fitness data)")
    ax.set_ylabel("Real experimental fitness (Wu et al. 2016)")
    ax.set_title(f"GB1: ESM-2 zero-shot vs. real fitness\nSpearman rho = {rho:.3f} (n={len(df)})")
    fig.tight_layout()
    out_png = os.path.join(args.out, "esm2_vs_fitness.png")
    fig.savefig(out_png, dpi=150)
    print(f"Saved plot to {out_png}")

    # Save a short results summary
    summary_path = os.path.join(args.out, "RESULTS.md")
    with open(summary_path, "w") as f:
        f.write("# GB1 zero-shot ESM-2 results\n\n")
        f.write(f"- Model: `{args.model}`\n")
        f.write(f"- Variants scored: {len(df)}\n")
        f.write(f"- Spearman rho: **{rho:.3f}** (p = {pval:.2e})\n\n")
        f.write("By mutation count:\n\n")
        for k, sub in df.groupby("n_mutations"):
            if len(sub) < 3:
                continue
            r, p = spearmanr(sub["esm2_score"], sub["target"])
            f.write(f"- {k} mutation(s), n={len(sub)}: rho = {r:.3f} (p = {p:.2e})\n")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
