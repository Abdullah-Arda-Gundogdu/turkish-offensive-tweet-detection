"""Checks that every number written in the report comes from a saved result file.

Run from the project folder:  python report/check_numbers.py

It collects every number stored in results/*.json (rounded the way the report writes them),
adds a short list of values the report derives from them (differences, minutes, millions of
parameters) and of facts taken from the cited papers, and then lists every number in
report/main.tex that is in none of these sets. Each listed number must be explained or fixed.
"""
import json
import re
from pathlib import Path

RESULTS = Path("results")
TEX = Path("report/main.tex")


def collect_numbers(value, found):
    """Walks a JSON structure and stores every number (also numbers inside strings)."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        found.add(float(value))
    elif isinstance(value, str):
        for match in re.findall(r"\d+(?:\.\d+)?", value):
            found.add(float(match))
    elif isinstance(value, dict):
        for key, item in value.items():
            collect_numbers(key, found)
            collect_numbers(item, found)
    elif isinstance(value, list):
        for item in value:
            collect_numbers(item, found)


saved = set()
for path in sorted(RESULTS.glob("*.json")):
    with open(path) as file:
        collect_numbers(json.load(file), saved)

# Every way the report may write a saved number: as it is, or rounded to 0-5 decimals.
allowed = set()
for number in saved:
    allowed.add(number)
    for digits in range(0, 6):
        allowed.add(round(number, digits))

with open(RESULTS / "final_tables.json") as file:
    final = json.load(file)
with open(RESULTS / "transformers.json") as file:
    transformers = json.load(file)
with open(RESULTS / "classical_and_cnn.json") as file:
    classical = json.load(file)

validation = {row["name"]: row for row in final["validation_table"]}

# Values the report derives from saved numbers.
derived = {}
derived["kNN gain from the wider grid"] = validation["pca_knn_wide"]["macro_f1"] - validation["pca_knn"]["macro_f1"]
derived["BERTurk minus XLM-R"] = validation["berturk"]["macro_f1"] - validation["xlmr"]["macro_f1"]
for pca_name, tfidf_name in [("pca_knn", "tfidf5k_knn"), ("pca_lr", "tfidf5k_lr"),
                             ("pca_svm", "tfidf5k_svm"), ("pca_gb", "tfidf5k_gb")]:
    derived[f"gain without PCA, {pca_name}"] = validation[tfidf_name]["macro_f1"] - validation[pca_name]["macro_f1"]
for row in final["test_table"]:
    derived[f"validation minus test, {row['name']}"] = row["val_macro_f1"] - row["macro_f1"]
    derived[f"test minus validation, {row['name']}"] = row["macro_f1"] - row["val_macro_f1"]
for name, run in transformers["fine_tuning_runs"].items():
    derived[f"minutes, {name}"] = run["total_time_s"] / 60
    derived[f"million parameters, {name}"] = run["n_params"] / 1e6
derived["notebook 02 minutes"] = (sum(run["total_time_s"] for run in transformers["fine_tuning_runs"].values())
                                  + transformers["frozen_embeddings"]["total_time_s"]) / 60
derived["TextCNN minutes"] = classical["textcnn"]["time_s"] / 60
derived["XLM-R / BERTurk parameters"] = (transformers["fine_tuning_runs"]["xlmr"]["n_params"]
                                        / transformers["fine_tuning_runs"]["berturk"]["n_params"])
n_val = classical["data"]["n_val"]
n_val_off = classical["data"]["n_val_off"]
derived["validation NOT tweets"] = n_val - n_val_off
derived["always-NOT accuracy (%)"] = 100 * (n_val - n_val_off) / n_val
derived["PCA variance (%)"] = 100 * classical["pca_variance"]
derived["TextCNN tokens longer than 64 (%), printed share 0.0019"] = 0.19
derived["TextCNN parameters (millions), printed 3,807,065"] = 3.807065
for value in derived.values():
    for digits in range(0, 6):
        allowed.add(round(value, digits))

# Facts from the cited papers and the dataset README (checked by hand in the PDFs).
PAPER_FACTS = {
    31756: "training tweets (SemEval-2020 Table 1)",
    6131: "OFF training tweets (SemEval-2020 Table 1)",
    19.31: "6,131 / 31,756",
    4820: "doubly annotated tweets (Coltekin 2020)",
    92.3: "agreement (Coltekin 2020)",
    0.761: "Cohen's kappa (Coltekin 2020)",
    46: "Turkish submissions (SemEval-2020)",
    0.8258: "best Turkish team (SemEval-2020 Table 11)",
    0.8167: "second Turkish team",
    0.8141: "third Turkish team",
    0.8101: "fourth Turkish team",
    0.7967: "fifth Turkish team",
    0.4435: "majority baseline (SemEval-2020)",
    100: "XLM-R languages; filters; components",
}
allowed.update(float(number) for number in PAPER_FACTS)

# Settings, years, grid values and other numbers that are part of the method description.
SETTINGS = {
    0, 1, 2, 3, 4, 5, 6, 10, 32, 64, 85, 128, 384, 470,          # method settings
    0.01, 0.1, 0.2, 0.5, 0.05, 0.95, 2.5, 97.5, 1000, 5000, 100000,  # grids, dropout, percentiles
    15, 99,                                                       # 85/15 split; thebibliography width
    2004, 2011, 2012, 2014, 2017, 2019, 2020, 2026,               # years
    3.11,                                                         # Python version
    1425, 1447, 6174, 6184, 1415, 1420, 1746, 1751, 4171, 4186, 8440, 8451, 3982, 3992,
    4512, 4525, 388, 395, 995, 1005, 38, 45, 2825, 2830, 30, 33, 12, 14,  # pages and volumes
    1910.01108, 10.5281, 3770924,                                 # arXiv and DOI numbers
    95, 1993, 231401029,                                          # 95% CI, book year, student ID
}
allowed.update(float(number) for number in SETTINGS)

text = TEX.read_text()
text = re.sub(r"%.*", "", text)  # ignore LaTeX comments
unknown = []
for match in re.finditer(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?", text):
    token = match.group(0)
    number = float(token.replace(",", ""))
    if number not in allowed:
        line = text[:match.start()].count("\n") + 1
        unknown.append((line, token))

print(f"numbers in main.tex not found in the results or the allowed lists: {len(unknown)}")
for line, token in unknown:
    print(f"  line {line}: {token}")
print("\nDerived values used by the report:")
for name, value in derived.items():
    print(f"  {name}: {value:.4f}")
