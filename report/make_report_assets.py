"""Builds the tables and figures of the final report from the saved results.

Run from the project folder:  python report/make_report_assets.py

It reads only results/*.json (written by notebooks 01-04), so every number in the tables
and in the two redrawn figures comes from a saved output file. It writes:
  report/tables/validation.tex          all models on the validation split
  report/tables/test.tex                the five family-best models on the official test set
  report/tables/errors.tex              the hand-checked error categories
  report/figures/fig_pca_ablation.png   Fig. 2, redrawn from final_tables.json
  report/figures/fig_test_macro_f1.png  Fig. 3, redrawn from final_tables.json
  report/figures/grid_widening.png      Fig. 1, copied from the notebook output
The notebook versions of Figs. 2 and 3 had legends too small to read in a two-column page,
so they are redrawn here at column width with the same values and the table names.
"""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path("results")
REPORT = Path("report")
TABLES = REPORT / "tables"
FIGURES = REPORT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

with open(RESULTS / "final_tables.json") as file:
    final = json.load(file)
with open(RESULTS / "classical_and_cnn.json") as file:
    classical = json.load(file)
with open(RESULTS / "error_categories.json") as file:
    errors = json.load(file)


def f4(value):
    """Four decimals, as in the weekly forms."""
    return f"{value:.4f}"


def f2(value):
    return f"{value:.2f}"


# Display names. The settings themselves are taken from the result files below.
MODEL_LABELS = {
    "pca_knn": "kNN",
    "pca_knn_wide": "kNN, wider grid",
    "pca_lr": "Logistic regression",
    "pca_tree": "Decision tree",
    "pca_rf": "Random forest",
    "pca_gb": "Gradient boosting",
    "pca_svm": "Linear SVM",
    "pca_mlp": "MLP",
    "tfidf5k_knn": "kNN",
    "tfidf5k_lr": "Logistic regression",
    "tfidf5k_svm": "Linear SVM",
    "tfidf5k_gb": "Gradient boosting",
    "tfidf_word_lr": "Logistic regression",
    "tfidf_char_lr": "Logistic regression",
    "textcnn": "TextCNN",
    "minilm_lr": "MiniLM + LR",
    "distilbert": "DistilBERT-tr",
    "berturk": "BERTurk",
    "xlmr": "XLM-R base",
}

FEATURE_LABELS = {
    "pca_svm": "PCA-100, standardised",
    "pca_mlp": "PCA-100, standardised",
    "tfidf5k_knn": "word 1--2-gram, 5k",
    "tfidf5k_lr": "word 1--2-gram, 5k",
    "tfidf5k_svm": "word 1--2-gram, 5k",
    "tfidf5k_gb": "word 1--2-gram, 5k",
    "tfidf_word_lr": "word 1--2-gram, 100k",
    "tfidf_char_lr": "char 2--5-gram, 100k",
    "textcnn": "token ids, len.\\ 64",
    "minilm_lr": "frozen 384-d embedding",
    "distilbert": "subword tokens, len.\\ 128",
    "berturk": "subword tokens, len.\\ 128",
    "xlmr": "subword tokens, len.\\ 128",
}

FAMILIES = [
    ("pca100", "(a) Word TF-IDF 1--2-grams (5k) $\\rightarrow$ PCA-100 (weekly pipeline)"),
    ("tfidf_no_pca", "(b) TF-IDF without PCA"),
    ("textcnn", "(c) CNN on token sequences"),
    ("frozen_embeddings", "(d) Frozen sentence embeddings"),
    ("transformer", "(e) Fine-tuned Transformers (2 epochs)"),
]

ORDER = ["pca_knn", "pca_knn_wide", "pca_lr", "pca_tree", "pca_rf", "pca_gb", "pca_svm", "pca_mlp",
         "tfidf5k_knn", "tfidf5k_lr", "tfidf5k_svm", "tfidf5k_gb", "tfidf_word_lr", "tfidf_char_lr",
         "textcnn", "minilm_lr", "distilbert", "xlmr", "berturk"]

WEEKLY = {"pca_knn": "U2", "pca_lr": "U3", "pca_tree": "U4", "pca_rf": "U5", "pca_gb": "U5",
          "pca_svm": "U6", "pca_mlp": "U7"}


def setting_text(row):
    """Shortens the setting string saved by the notebooks; the numbers are kept as saved."""
    text = row["setting"]
    replacements = [
        (" (weekly grid)", ""), (" (wide grid)", ""),
        ("class_weight=balanced", "balanced"), ("class_weight=None", "no weights"),
        ("learning_rate=", "lr "), ("max_iter=", "iter.\\ "), ("max_depth=", "depth "),
        ("linear, ", ""), ("entropy, ", ""),
        (" x 100", "$\\times$100"), ("(128, 64)", "128--64"),
        ("MiniLM-L12 (384-d, frozen) + LR, ", ""),
        ("dbmdz/distilbert-base-turkish-cased, fine-tuned 2 epochs", "dbmdz cased"),
        ("dbmdz/bert-base-turkish-cased, fine-tuned 2 epochs", "dbmdz cased"),
        ("FacebookAI/xlm-roberta-base, fine-tuned 2 epochs", "multilingual"),
        ("k=", "$k$="), ("C=", "$C$="),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


validation = {row["name"]: row for row in final["validation_table"]}
selected = {row["name"] for row in final["test_models"]}

lines = [
    "\\begin{table*}[t]",
    "\\centering",
    "\\caption{Validation results of all models (4,764 tweets, 920 OFF). The threshold is the OFF-probability cut-off "
    "chosen on validation. OFF P and OFF R are the precision and recall of the OFF class. Bold: the best model of each "
    "family by validation macro-F1; only these five were scored on the test set. $^\\dagger$: rerun of a weekly model; "
    "its macro-F1 equals the weekly value (week in brackets). Always predicting NOT gives "
    + f4(classical["data"]["always_not_val_macro_f1"]) + " macro-F1.}",
    "\\label{tab:validation}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{llllccccc}",
    "\\toprule",
    "Model & Features & Selected setting & & Thr. & Macro-F1 & ROC-AUC & OFF P & OFF R \\\\",
    "\\midrule",
]
for family, family_label in FAMILIES:
    lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{family_label}}}}} \\\\")
    for name in ORDER:
        row = validation[name]
        if row["family"] != family:
            continue
        label = MODEL_LABELS[name]
        week = ""
        if name in WEEKLY:
            label += "$^\\dagger$"
            week = f"({WEEKLY[name]})"
        features = FEATURE_LABELS.get(name, "PCA-100")
        macro_f1 = f4(row["macro_f1"])
        if name in selected:
            macro_f1 = f"\\textbf{{{macro_f1}}}"
            label = f"\\textbf{{{label}}}"
        lines.append(" & ".join([label, features, setting_text(row), week, f2(row["threshold"]), macro_f1,
                                 f4(row["roc_auc"]), f4(row["off_precision"]), f4(row["off_recall"])])
                     + " \\\\")
    lines.append("\\addlinespace")
lines[-1] = "\\bottomrule"
lines += ["\\end{tabular}}", "\\end{table*}"]
(TABLES / "validation.tex").write_text("\n".join(lines) + "\n")

# Test table: the five family-best models, in the order of their validation macro-F1.
test_lines = [
    "\\begin{table*}[t]",
    "\\centering",
    "\\caption{Official test set (3,528 tweets, " + str(final["test_set"]["n_off"]) + " OFF), read once. "
    "Each model uses its validation threshold. CI: 95\\% percentile bootstrap interval of the test macro-F1 "
    "(" + f"{final['bootstrap']['n_bootstrap']:,}" + " resamples, the same resamples for all models). "
    "Always predicting NOT gives " + f4(final["test_set"]["always_not_macro_f1"]) + " macro-F1 on the test set.}",
    "\\label{tab:test}",
    "\\resizebox{\\textwidth}{!}{%",
    "\\begin{tabular}{lccccccccccc}",
    "\\toprule",
    "Model (family) & Thr. & Val.\\ F1 & \\textbf{Test F1} & 95\\% CI & ROC-AUC & OFF P & OFF R & TN & FP & FN & TP \\\\",
    "\\midrule",
]
FAMILY_SHORT = {"pca100": "a", "tfidf_no_pca": "b", "textcnn": "c", "frozen_embeddings": "d", "transformer": "e"}


def test_label(row):
    """Short model name with its family letter, used in Table II and Fig. 3."""
    name = row["name"]
    label = MODEL_LABELS[name]
    if name == "tfidf_char_lr":
        label = "Char n-gram LR"
    if name == "pca_gb":
        label = "PCA-100 GB"
    return label + f" ({FAMILY_SHORT[row['family']]})"


for row in final["test_table"]:
    label = test_label(row)
    ci = f"[{f4(row['ci_low'])}, {f4(row['ci_high'])}]"
    test_lines.append(" & ".join([label, f2(row["threshold"]), f4(row["val_macro_f1"]),
                                  f"\\textbf{{{f4(row['macro_f1'])}}}", ci, f4(row["roc_auc"]),
                                  f4(row["off_precision"]), f4(row["off_recall"]),
                                  str(row["tn"]), str(row["fp"]), str(row["fn"]), str(row["tp"])]) + " \\\\")
test_lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
(TABLES / "test.tex").write_text("\n".join(test_lines) + "\n")

# Error categories (validation errors of BERTurk, checked by hand).
CATEGORY_LABELS = {
    "explicit_profanity": "Explicit swear word or slur",
    "obfuscated_profanity": "Hidden or unfinished swear word",
    "implicit_insult": "Insult without swear words",
    "identity_attack": "Attack on ethnicity, religion, gender",
    "sarcasm_irony": "Sarcasm or irony",
    "political_or_group_criticism": "Harsh political/group criticism",
    "trigger_word_harmless_use": "Offensive-looking word, harmless use",
    "negative_tone_no_target": "Negative tone, no target",
    "label_doubtful": "Gold label looks wrong to me",
    "unclear": "Unclear",
}
analysis = final["error_analysis"]
error_lines = [
    "\\begin{table}[t]",
    "\\centering",
    "\\caption{Categories of " + str(errors["n_rows"]) + " validation errors of BERTurk (threshold "
    + f2(analysis["threshold"]) + "): " + str(analysis["n_sampled_each"]) + " random false negatives (FN, "
    "missed OFF) out of " + str(analysis["n_false_negatives"]) + " and " + str(analysis["n_sampled_each"])
    + " random false positives (FP, false alarms) out of " + str(analysis["n_false_positives"]) + ".}",
    "\\label{tab:errors}",
    "\\small",
    "\\begin{tabular}{lccc}",
    "\\toprule",
    "Category & FN & FP & Total \\\\",
    "\\midrule",
]
for category, counts in errors["counts"].items():
    error_lines.append(" & ".join([CATEGORY_LABELS[category], str(counts["false_negative"]),
                                   str(counts["false_positive"]), str(counts["total"])]) + " \\\\")
error_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(TABLES / "errors.tex").write_text("\n".join(error_lines) + "\n")

# Figures. A two-column IEEE page has columns 3.5 inches wide, so the figures are drawn at that
# width with 8-point text; LaTeX then shows them at their real size and the text stays readable.
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7})
COLUMN_WIDTH_INCHES = 3.5

# Fig. 2: the same four classifiers on the 5,000-feature word TF-IDF, with and without PCA-100.
pairs = [("kNN", "pca_knn", "tfidf5k_knn"), ("LR", "pca_lr", "tfidf5k_lr"),
         ("Linear SVM", "pca_svm", "tfidf5k_svm"), ("GB", "pca_gb", "tfidf5k_gb")]
positions = list(range(len(pairs)))
with_pca = [validation[pca_name]["macro_f1"] for _, pca_name, _ in pairs]
without_pca = [validation[tfidf_name]["macro_f1"] for _, _, tfidf_name in pairs]
bar_width = 0.38

fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_INCHES, 2.3))
ax.bar([p - bar_width / 2 for p in positions], with_pca, bar_width, label="with PCA-100", color="tab:blue")
ax.bar([p + bar_width / 2 for p in positions], without_pca, bar_width, label="without PCA", color="tab:orange")
ax.axhline(classical["data"]["always_not_val_macro_f1"], color="gray", linestyle=":", linewidth=1,
           label="always NOT")
ax.set_xticks(positions)
ax.set_xticklabels([label for label, _, _ in pairs])
ax.set_ylabel("Validation macro-F1")
ax.set_ylim(0.4, 0.8)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)  # above the plot
fig.tight_layout()
fig.savefig(FIGURES / "fig_pca_ablation.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Fig. 3: validation and test macro-F1 of the five family-best models, with the bootstrap interval.
test_rows = final["test_table"]
positions = list(range(len(test_rows)))
val_scores = [row["val_macro_f1"] for row in test_rows]
test_scores = [row["macro_f1"] for row in test_rows]
error_below = [row["macro_f1"] - row["ci_low"] for row in test_rows]
error_above = [row["ci_high"] - row["macro_f1"] for row in test_rows]

fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_INCHES, 2.4))
ax.bar([p - bar_width / 2 for p in positions], val_scores, bar_width, label="validation", color="#9ecae1")
ax.bar([p + bar_width / 2 for p in positions], test_scores, bar_width, label="test (95% CI)", color="#3182bd",
       yerr=[error_below, error_above], capsize=2, error_kw={"linewidth": 0.8})
ax.axhline(final["test_set"]["always_not_macro_f1"], color="gray", linestyle=":", linewidth=1,
           label="always NOT (test)")
ax.set_xticks(positions)
ax.set_xticklabels([test_label(row) for row in test_rows], rotation=20, ha="right")
ax.set_ylabel("Macro-F1")
ax.set_ylim(0.4, 0.9)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)  # above the plot
fig.tight_layout()
fig.savefig(FIGURES / "fig_test_macro_f1.png", dpi=300, bbox_inches="tight")
plt.close(fig)

shutil.copy(Path("figures") / "grid_widening.png", FIGURES / "grid_widening.png")

print("wrote", sorted(path.name for path in TABLES.iterdir()), "and", sorted(path.name for path in FIGURES.iterdir()))
