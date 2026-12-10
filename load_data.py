"""
load_data.py
------------
Loads the GB1 protein fitness landscape dataset (Wu et al. 2016, eLife;
redistributed via the FLIP benchmark, Dallago et al. 2021) and figures out,
for every variant, which positions differ from wild type (WT).

Data source: https://github.com/J-SNACKKB/FLIP (splits/gb1/one_vs_rest.csv)
Original assay: Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R. "Adaptation in
protein fitness landscapes is facilitated by indirect paths." eLife 2016.
https://doi.org/10.7554/eLife.16965

The "one_vs_rest" split trains on wild type + all single mutants and tests on
everything else (doubles and higher-order combinations at the same 4 sites:
V39, D40, G41, V54). We use the whole file (train+test rows) as one scored
set, since we are not training anything -- we are testing a zero-shot
(no-training) prediction method against real experimental fitness values.
"""

from __future__ import annotations

import pandas as pd


def hamming(a: str, b: str) -> int:
    """Number of positions at which two equal-length strings differ."""
    return sum(1 for x, y in zip(a, b) if x != y)


def load_gb1(csv_path: str) -> tuple[pd.DataFrame, str]:
    """
    Load the GB1 split CSV and recover the wild-type (WT) sequence.

    Returns
    -------
    df : DataFrame with columns [sequence, target, set, mutations, positions]
         `mutations` is a list of (0-indexed position, wt_aa, mut_aa) tuples.
         `positions` is the sorted tuple of mutated positions (empty for WT).
    wt_sequence : the recovered wild-type sequence string.
    """
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["sequence", "target"]).reset_index(drop=True)

    # The "train" rows in one_vs_rest.csv are, by construction, WT + every
    # single mutant. WT is the sequence with the smallest total Hamming
    # distance to all the other training sequences (every single mutant is
    # exactly 1 substitution away from WT; nothing else is that close to
    # everything simultaneously).
    train = df[df["set"] == "train"].reset_index(drop=True)
    seqs = train["sequence"].tolist()
    totals = [sum(hamming(s, o) for o in seqs) for s in seqs]
    wt_sequence = seqs[totals.index(min(totals))]

    mutations_col = []
    positions_col = []
    for seq in df["sequence"]:
        muts = [
            (pos, wt_sequence[pos], seq[pos])
            for pos in range(len(wt_sequence))
            if wt_sequence[pos] != seq[pos]
        ]
        mutations_col.append(muts)
        positions_col.append(tuple(sorted(p for p, _, _ in muts)))

    df["mutations"] = mutations_col
    df["positions"] = positions_col
    df["n_mutations"] = df["mutations"].apply(len)

    return df, wt_sequence


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/gb1_one_vs_rest.csv"
    df, wt = load_gb1(path)
    print(f"Loaded {len(df)} variants. WT length = {len(wt)}")
    print("Mutation-count distribution:")
    print(df["n_mutations"].value_counts().sort_index())
    print("\nAll mutated positions seen in the dataset (0-indexed):")
    all_positions = sorted({p for tup in df["positions"] for p in tup})
    print(all_positions)
