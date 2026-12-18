# Offensive Language Detection in Turkish Tweets

Term project for BİL/YAP 470 Machine Learning (TOBB University of Economics and Technology, Fall 2026)
by Abdullah Arda Gündoğdu.

The final report is [`report/231401029_Final_Report.pdf`](report/231401029_Final_Report.pdf).
It compares classical classifiers on PCA-compressed TF-IDF features, the same classifiers without PCA,
character n-gram TF-IDF, a TextCNN, frozen sentence embeddings and three fine-tuned Transformers
(BERTurk, Turkish DistilBERT, XLM-R) on OffensEval-TR 2020 (binary task: NOT vs OFF).

| Model (best of each family, chosen on validation) | Validation macro-F1 | Official test macro-F1 |
|---|---|---|
| BERTurk (fine-tuned) | 0.8297 | 0.8079 |
| Character 2–5-gram TF-IDF + logistic regression | 0.7760 | 0.7642 |
| Frozen MiniLM embeddings + logistic regression | 0.7062 | 0.6977 |
| TextCNN | 0.6689 | 0.6753 |
| TF-IDF → PCA-100 + gradient boosting | 0.6511 | 0.6375 |

All numbers come from `results/final_tables.json`; the full validation table of all 19 models is in the report.

## Data

OffensEval-TR 2020 (Çöltekin, LREC 2020; Zampieri et al., SemEval 2020), licence CC-BY,
<https://coltekin.github.io/offensive-turkish/>. The archive is **not** stored here; the notebooks download
`data/offenseval2020-turkish.zip` when it is missing.

`data/split_ids.csv` holds the tweet ids of the fixed stratified 85/15 train/validation split
(`random_state=470`; 26,992 training and 4,764 validation tweets). Every notebook recomputes the split and
asserts that it equals this file.

## Notebooks (run in this order, from the repository root)

| Notebook | What it does | Hardware / time on an Apple M4 Max |
|---|---|---|
| `01_classical_and_cnn.ipynb` | Classical models with and without PCA, wider grids, char n-grams, TextCNN | CPU, about 22 min |
| `02_transformers.ipynb` | Frozen MiniLM + LR; fine-tuning of BERTurk, DistilBERT, XLM-R | GPU (MPS or CUDA, also Colab), about 27 min |
| `03_test_and_analysis.ipynb` | **The only notebook that reads the official test labels**: scores the five family-best models once, bootstrap CIs, error samples | CPU, seconds |
| `04_error_categories.ipynb` | Counts the hand-checked error categories (validation only) | CPU, seconds |

Rules used throughout: seed 470; every fit (vectoriser, PCA, scaler, vocabulary, model) on the training split only;
hyperparameters and decision thresholds (grid 0.05–0.95, step 0.01, maximising macro-F1) chosen on validation only.

Outputs: metrics in `results/*.json`, per-tweet probabilities in `results/preds/`, figures in `figures/`.

## Environment

```bash
pip install -r requirements.txt
```

Python 3.11. Fine-tuning results can differ slightly across GPUs and PyTorch versions
(see the report, Sections V and VII).

## Rebuilding the report

```bash
python3 report/build_pdf.py
```

This regenerates the tables and figures from `results/`, runs `report/check_numbers.py` (which lists any
number in `main.tex` that is not in the saved results) and compiles `main.tex` with pdfLaTeX (IEEEtran).

## Use of AI tools

Claude (Anthropic) helped write the code and draft the report; see the report's "Use of AI Tools" section
for what it did and what I checked or changed.
