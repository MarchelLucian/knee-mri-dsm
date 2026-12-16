"""Split KneeMRI into fine-tuning, tuning and test sets, and choose the 10%, 25% and 50% fine-tuning subsets.

60/20/20 by exam, seed 42. The test set has the same share of injured exams as the whole dataset. The other
exams are divided between fine-tuning and tuning with the same share of each diagnosis (healthy, partially
injured, completely ruptured). The subsets are taken only from the fine-tuning set, with the same share of each
diagnosis, and each one contains the smaller ones. The metadata has no patient ID, so the split is by exam.

The output (data/kneemri_splits.csv) has one row per volume and no labels.

Usage:
    python -m src.data.kneemri_split --metadata /path/to/KneeMRI/metadata.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import KNEEMRI_DIR, ROOT, SEED

KNEEMRI_SPLITS_CSV = ROOT / "data" / "kneemri_splits.csv"
PERCENTAGES = [10, 25, 50]
EXCLUDED = ["984110"]  # same image as exam 984116, which is in the test set


def read_metadata(path):
    """One row per volume: exam_id, volume, diagnosis (0, 1, 2) and label (1 = partial or complete injury)."""
    meta = pd.read_csv(path)
    return pd.DataFrame({"exam_id": meta["examId"].astype(str), "volume": meta["volumeFilename"],
                         "diagnosis": meta["aclDiagnosis"], "label": (meta["aclDiagnosis"] > 0).astype(int)})


def split_exams(diagnosis, seed=SEED):
    """{exam_id: set}. diagnosis: one value per exam, indexed by exam_id."""
    rng, split = np.random.default_rng(seed), {}
    for injured in [False, True]:
        ids = rng.permutation(sorted(diagnosis.index[(diagnosis > 0) == injured]))
        n_test = round(0.2 * len(ids))
        split.update({e: "test" for e in ids[:n_test]})
        rest = [e for e in ids[n_test:] if e not in EXCLUDED]
        for value in sorted(set(diagnosis[rest])):
            group = [e for e in rest if diagnosis[e] == value]
            n_tuning = round(0.25 * len(group))  # 25% of the remaining 80% = 20% of all exams
            split.update({e: "tuning" if i < n_tuning else "finetune" for i, e in enumerate(group)})
    split.update({e: "excluded" for e in EXCLUDED})
    return split


def choose_subsets(diagnosis, seed=SEED):
    """{percentage: exam_ids}. diagnosis: one value per exam of the fine-tuning set."""
    rng = np.random.default_rng(seed)
    chosen = {p: set() for p in PERCENTAGES}
    for value in sorted(diagnosis.unique()):
        ids = rng.permutation(sorted(diagnosis.index[diagnosis == value]))
        for p in PERCENTAGES:
            chosen[p].update(ids[:round(p / 100 * len(ids))])
    return chosen


def make_split(table):
    """Add the columns split, ft10, ft25 and ft50 (1 = the volume is in that subset)."""
    table = table.copy()
    diagnosis = table.groupby("exam_id")["diagnosis"].max()
    table["split"] = table["exam_id"].map(split_exams(diagnosis))
    chosen = choose_subsets(diagnosis[table.loc[table["split"] == "finetune", "exam_id"].unique()])
    for p in PERCENTAGES:
        table[f"ft{p}"] = table["exam_id"].isin(chosen[p]).astype(int)
    return table


def counts(table):
    """Volumes, exams and exams per diagnosis of each set and subset."""
    parts = [(s, table[table["split"] == s]) for s in ["finetune", "tuning", "test", "excluded"]]
    parts += [(f"ft{p}", table[table[f"ft{p}"] == 1]) for p in PERCENTAGES]
    rows = []
    for name, part in parts:
        exams = part.drop_duplicates("exam_id")["diagnosis"]
        rows.append({"set": name, "volumes": len(part), "exams": len(exams), "healthy": int((exams == 0).sum()),
                     "partial": int((exams == 1).sum()), "complete": int((exams == 2).sum())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metadata", type=Path, default=KNEEMRI_DIR / "metadata.csv")
    parser.add_argument("--out", type=Path, default=KNEEMRI_SPLITS_CSV)
    args = parser.parse_args()

    table = make_split(read_metadata(args.metadata))
    print(counts(table).to_string(index=False))
    table.drop(columns=["diagnosis", "label"]).to_csv(args.out, index=False)
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
