# Zero-shot protein fitness prediction with ESM-2

**Does a protein language model that has never seen a fitness measurement predict real mutation effects anyway?**

This project reproduces a current technique from computational protein engineering, zero-shot variant effect prediction with a protein language model (Meier et al. 2021, NeurIPS, *"Language models enable zero-shot prediction of the effects of mutations on protein function"*) and tests it against a real, published, wet-lab based dataset available publicly: the GB1 combinatorial mutagenesis fitness landscape (Wu et al. 2016, *eLife*; ~8,700 variants spanning wild type through quadruple mutants), redistributed via the [FLIP benchmark](https://github.com/J-SNACKKB/FLIP).

No training happens anywhere in the scoring step. ESM-2 is only ever asked "what amino acid is most likely to go here, given the rest of the sequence?" it is a task it learned from ~65 million natural protein sequences, with no concept of "fitness" at all. The question this project answers is whether that purely sequence-based, self-supervised knowledge happens to line up with real experimental measurements of protein function.

## Why this project

This was built to sit at the intersection of two things that rarely show up together on a biomedical engineering resume: hands-on wet-lab protein engineering experience (cytochrome P450 variant engineering, DSF thermostability characterization) and the computational, protein-language-model-based methods that are increasingly how biotech/pharma R&D and computational protein design teams actually operate. It's a genuine, from-scratch reproduction of a real method against real data, not a tutorial copy-paste.

## Repository structure

```
.
├── data/
│   └── gb1_one_vs_rest.csv        # Real GB1 fitness data (CC BY 4.0), via FLIP
├── src/
│   ├── load_data.py                # Loads data, recovers WT sequence, finds mutated positions
│   ├── esm_zero_shot.py            # Masked-marginal zero-shot scoring (Meier et al. 2021 method)
│   └── run_analysis.py             # End-to-end: score all variants, correlate with real fitness, plot
├── notebooks/
│   └── GB1_ESM2_ZeroShot.ipynb     # Self-contained Colab notebook — run this for real results
├── smoke_test/
│   ├── esm_vocab.txt                # Public ESM-2 vocabulary (fixed, documented token set)
│   └── run_smoke_test.py            # Validates the pipeline offline with a tiny random model
└── results/                         # Output of src/run_analysis.py lands here
```

## How to run this

**Downloading real pretrained ESM-2 weights requires normal internet access to huggingface.co.** If your environment can reach the internet freely (your own laptop, or Google Colab), use the real pipeline. If it can't (e.g. a locked-down sandbox), the smoke test proves the logic is correct without needing any external downloads.

### Option A is to get the real result (recommended): Google Colab

Open `notebooks/GB1_ESM2_ZeroShot.ipynb` in Google Colab (File → Upload notebook, or drag it into https://colab.research.google.com). Run all cells top to bottom. It downloads the real GB1 dataset directly from GitHub and a real pretrained ESM-2 checkpoint from Hugging Face, then reports the actual Spearman correlation and a scatter plot.

### Option B - run locally with internet access

```bash
pip install -r requirements.txt
python src/run_analysis.py --data data/gb1_one_vs_rest.csv --model facebook/esm2_t12_35M_UR50D --out results/
```

Try a bigger checkpoint (`facebook/esm2_t30_150M_UR50D` or `facebook/esm2_t33_650M_UR50D`) to see whether the correlation improves with model scale — this is exactly the question the original ESM-2 paper investigates.

### Option C is to see offline mechanical verification (no internet needed at all)

```bash
pip install -r requirements.txt
python smoke_test/run_smoke_test.py
```

This builds a tiny, randomly-initialized model that shares the real ESM-2 architecture and tokenizer vocabulary, runs the *exact same* scoring code against the real GB1 data, and checks that: the wild-type sequence scores exactly 0.0, every variant gets a distinct finite score, and nothing crashes. It will **not** produce a meaningful correlation (the weights are random noise) — it only proves the surrounding pipeline is bug-free, so Option A or B works correctly the first time you have internet access to real weights.

## Method, briefly

For each variant, GB1 differs from wild type at up to 4 fixed positions (V39, D40, G41, V54). For each of those 4 positions, we mask it in the wild-type sequence and ask ESM-2 for its predicted probability of every amino acid at that spot. A variant's zero-shot score is:

```
score = sum over mutated positions of [ log P(mutant amino acid) − log P(wild-type amino acid) ]
```

Because only 4 positions ever vary across all ~8,700 variants, this needs only **4 forward passes through the model total** — not one per variant — which is why this runs in seconds even on a CPU.

## Data source & license

GB1 fitness data: Wu NC, Dai L, Olson CA, Lloyd-Smith JO, Sun R. *"Adaptation in protein fitness landscapes is facilitated by indirect paths."* eLife 2016;5:e16965. https://doi.org/10.7554/eLife.16965 — data licensed CC BY 4.0, redistributed via [J-SNACKKB/FLIP](https://github.com/J-SNACKKB/FLIP) (AFL-3.0 for the repackaged split files).

Method: Meier J, Rao R, Verkuil R, Liu J, Sercu T, Rives A. *"Language models enable zero-shot prediction of the effects of mutations on protein function."* NeurIPS 2021. https://arxiv.org/abs/2106.09553

Model: ESM-2 (Lin et al. 2023, *Science*), via the `facebook/esm2_*` checkpoints on the Hugging Face Hub.
