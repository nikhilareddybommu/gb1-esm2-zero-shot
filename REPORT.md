# Can an AI that's never seen a lab result still predict one? Testing ESM-2 on real protein mutation data

## The one-sentence version

We took an AI model that only ever learned from protein sequences (never from lab experiments), asked it to guess which mutations to a protein would be harmful or harmless, and checked those guesses against ~8,700 real, physically-measured lab results — and found the AI's guesses lined up with reality, but only for the most heavily mutated proteins, not the lightly mutated ones.

---

## 1. The question we wanted to answer

There's a type of AI model, called a **protein language model**, that works a lot like ChatGPT — except instead of being trained to predict the next word in a sentence, it's trained to predict the next amino acid in a protein sequence. It learns this purely from reading millions of real protein sequences found in nature. It is never told anything about which proteins work well, which are stable, or which are broken — it only ever sees sequences.

That raises an obvious question: if a model only knows "what sequences look natural," can it still be useful for something it was never directly taught — like guessing whether a specific mutation will break a protein or leave it working fine? That's called **zero-shot prediction**: asking a model to do a task it was never trained for, using only the general knowledge it picked up elsewhere.

This project tests that question directly, using real experimental data, rather than taking it on faith.

## 2. The AI model we used: ESM-2

**ESM-2** stands for **Evolutionary Scale Modeling, version 2**. It was built by Meta AI (Facebook's AI research lab) and published in 2023 in the journal *Science*. The name reflects the idea behind it: evolution has already "tested" an enormous number of protein sequences over billions of years in real living organisms, and by training on a huge collection of those sequences, the model implicitly absorbs a sense of which amino acids tend to appear together in working proteins, and which combinations look unnatural.

We used one of the smaller versions of this model (`facebook/esm2_t12_35M_UR50D`, about 35 million internal parameters) so that the analysis would run quickly without needing special hardware like a GPU.

## 3. The real experimental data we tested it against

We used a real, published dataset from a 2016 scientific paper:

> Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R. "Adaptation in protein fitness landscapes is facilitated by indirect paths." *eLife* 2016. https://doi.org/10.7554/eLife.16965

In that study, scientists took a small, well-studied protein called **GB1** and created thousands of mutated versions of it — changing up to 4 specific locations in the protein (positions commonly referred to as V39, D40, G41, and V54) — then physically measured, in the lab, how well each version performed its function. This produced a real "fitness landscape": a map of which combinations of mutations work and which don't, grounded entirely in physical experiments, not predictions.

We accessed this dataset through a public research archive called **FLIP** (https://github.com/J-SNACKKB/FLIP), which redistributes it in a cleaned-up, ready-to-use format. After removing a few incomplete rows, we had real data for **8,733 distinct variants** of this protein:

| Number of simultaneous mutations | How many variants |
|---|---|
| 0 (the original, unmutated protein) | 1 |
| 1 | 27 |
| 2 | 396 |
| 3 | 2,566 |
| 4 | 5,743 |

## 4. How the comparison actually works

For every mutation in the dataset, we:

1. Took the original (unmutated) protein sequence and "hid" one position from the AI model — similar to covering one letter of a word and asking someone to guess what it probably is.
2. Asked ESM-2 how likely it thought every possible amino acid was at that hidden spot, based purely on the surrounding sequence.
3. Compared how likely the model thought the *real, mutated* amino acid was, versus how likely it thought the *original* amino acid was. If the model considers the mutation much less likely than the original, that's read as the model predicting "this mutation is probably bad." If it considers the mutation about as likely, that's read as "probably harmless."
4. Added this up across however many positions were mutated in a given variant, to get one overall score per variant.

This scoring never involves any training on the real lab fitness numbers — the model's opinion is formed entirely from its prior knowledge of natural protein sequences. That's what makes the comparison that follows meaningful: if the model's scores line up with the real lab measurements, that's a genuine, untrained prediction succeeding, not the model having memorized the answer.

Because only 4 positions in the whole protein ever change across all 8,733 variants, this only required asking the model about those 4 positions one time each — not once per variant — so the entire analysis runs in well under a minute.

## 5. The results

### Overall result

Comparing the AI's scores against the real lab measurements across all 8,733 variants:

**Spearman correlation (rho) = 0.189** (p = 7.37 × 10⁻⁷¹)

In plain terms: there is a real, statistically solid relationship between the AI's untrained guesses and the real lab results — but it's a weak-to-modest one, not a strong one. The AI is picking up *some* real signal about protein function purely from sequence patterns, but it's far from a perfect predictor.

### Breaking the result down by how many mutations each variant had

This is where it gets more interesting, and where we initially guessed wrong before looking closely at the data:

| Mutation count | Number of variants | Correlation (rho) | Statistically significant? |
|---|---|---|---|
| 1 | 27 | -0.014 | No (p = 0.94) |
| 2 | 396 | -0.093 | No (p = 0.065, borderline) |
| 3 | 2,566 | 0.031 | No (p = 0.11) |
| 4 | 5,743 | **0.228** | **Yes** (p = 1.5 × 10⁻⁶⁸) |

The real signal is concentrated almost entirely in the variants with **4 simultaneous mutations** — which also happen to be the largest group, so they dominate the overall result reported above. For variants with 1, 2, or 3 mutations, there is no detectable relationship between the AI's guesses and real lab outcomes.

### Being honest about what this does and doesn't prove

Before running this, the expectation was the opposite: that the AI's simple "add up each mutation's individual effect" scoring method would work *best* on the simplest cases (single mutations) and get worse as mutations combine, because combining mutations can create complex interaction effects (called **epistasis**) that a simple additive score can't capture — and GB1 is in fact a classic example of a protein landscape with a lot of this kind of interaction. The real data didn't support that expectation.

A few honest caveats on reading too much into this:

- The single-mutation group only has 27 examples. That's too few to reliably detect a real effect even if one exists, so "no significant result" there mostly reflects limited statistical power, not proof of zero relationship.
- The 3-mutation group (2,566 examples) is large enough to trust, and it also shows no relationship — making the contrast between the 3-mutation group (no signal, well-powered) and the 4-mutation group (strong signal, well-powered) the most trustworthy part of this finding.
- One plausible explanation, offered here as a hypothesis rather than a proven conclusion: the model's scoring approach may be better at flagging variants where several mutations stack up to create an overall clearly bad combination, while being too coarse to reliably rank subtler effects from just one or two changes. Testing that properly would require a follow-up analysis (for example, checking whether the real fitness values and the AI's scores cover a narrower range in the smaller mutation-count groups).

## 6. What this project demonstrates

- A working, from-scratch reproduction of a real, current technique in computational protein engineering (the "zero-shot variant effect prediction" method from Meier et al. 2021, NeurIPS), rather than a tutorial copy-paste.
- Correct, careful handling of real experimental data: recovering the true wild-type sequence and exact mutated positions programmatically, and verifying the result matched the published experimental design (4 positions, exactly matching V39/D40/G41/V54 from the original paper).
- Honest scientific interpretation: forming a hypothesis ahead of time (simpler mutations should correlate better), testing it against real data, and revising the conclusion rather than reshaping the result to fit the original expectation.

## 7. How to reproduce this

The full code, a ready-to-run Google Colab notebook, and a step-by-step README are included in this repository. Running the notebook takes about 1–3 minutes (most of that is downloading the AI model and the dataset) and requires no special hardware.

## 8. Sources and credits

- **Experimental data:** Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R. "Adaptation in protein fitness landscapes is facilitated by indirect paths." *eLife* 2016;5:e16965. https://doi.org/10.7554/eLife.16965 (data licensed CC BY 4.0)
- **Data redistribution:** FLIP benchmark, Dallago et al. 2021 — https://github.com/J-SNACKKB/FLIP
- **Zero-shot scoring method:** Meier J, Rao R, Verkuil R, Liu J, Sercu T, Rives A. "Language models enable zero-shot prediction of the effects of mutations on protein function." NeurIPS 2021. https://arxiv.org/abs/2106.09553
- **Model:** ESM-2, Lin Z, et al. "Evolutionary-scale prediction of atomic-level protein structure with a language model." *Science* 2023. Model weights via the `facebook/esm2_*` checkpoints on Hugging Face.
