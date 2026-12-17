"""Evaluate the Milestone 3 models on one KneeMRI split, with the same volumes and the same code.

Variants (fixed before the test split is scored):
- MRNet: trained on Stanford and applied as it is (0%); fine-tuned from Stanford on 10, 25, 50 or 100% of the
  KneeMRI fine-tune volumes; control trained from ImageNet weights on the same volumes. Seed 42 is the main
  result; seeds 43 and 44 at 10% show how much a single run varies.
- ELNet: the same, with the control trained from scratch.
- trivial baseline: logistic regression on the number of slices, fitted on all fine-tune volumes (as in M2).

Before any metric, the script checks that every test-time file gives the same tuning scores and the same epoch
as the file used on tuning (so the test scores come from the model chosen on tuning), and writes the SHA-256 of
every input and of this code. Outputs in --out: input_sha256.txt; results.csv (AUC with 95% CI on all
volumes, on partial tears vs healthy and on complete tears vs healthy; sensitivity, specificity and accuracy at
0.5); paired.csv (paired AUC differences on the same volumes). Try it on tuning first; the test split is scored
once, at the end.

Usage:
    python -m src.eval.kneemri_evaluation --split tuning --mrnet /mnt/d/knee-mri/runs_kneemri \\
        --elnet /mnt/d/knee-mri/elnet_from_robert/runs --volumes $KNEEMRI_DIR/npy256 --out /mnt/d/knee-mri/m3_eval/tuning
    (the same with --split test, once, at the end)

MRNet run folders hold predictions_tuning_only.csv (written by training) and predictions.csv (tuning and test,
written by --predict-test); ELNet run folders hold predictions.csv (tuning) and predictions_test.csv (tuning and test).
"""

import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import KNEEMRI_DIR
from src.data.kneemri_split import read_metadata
from src.eval.metrics import evaluate, paired_auc_difference
from src.model.fuse_planes import check_outside_repo

SPLITS = Path(__file__).resolve().parents[2] / "data" / "kneemri_splits.csv"
PERCENTS = [10, 25, 50, 100]
CONTROL = {"MRNet": "imagenet", "ELNet": "scratch"}


def variants(mrnet_dir, elnet_dir):
    """{(model, init, percent, seed): (tuning file, test-time file)}. MRNet at 50% and 100% comes from the
    100-epoch runs: at 50% the ImageNet start, and at 100% both starts, had their best epoch among the last 5 of 50."""
    files = {("MRNet", "stanford", 0, 42): mrnet_dir / "stanford_0_seed42"}
    for init in ["stanford", "imagenet"]:
        for p in PERCENTS:
            files["MRNet", init, p, 42] = mrnet_dir / ("epochs100/" if p >= 50 else "") / f"{init}_{p}_seed42"
        for seed in [43, 44]:
            files["MRNet", init, 10, seed] = mrnet_dir / "seeds" / f"{init}_10_seed{seed}"
    files["ELNet", "stanford", 0, 42] = elnet_dir / "elnet_kneemri_stanford_ft0_seed42"
    for init in ["stanford", "scratch"]:
        for p in PERCENTS:
            files["ELNet", init, p, 42] = elnet_dir / f"elnet_kneemri_{init}_ft{p}_seed42"
    names = {"MRNet": ("predictions_tuning_only.csv", "predictions.csv"),
             "ELNet": ("predictions.csv", "predictions_test.csv")}
    return {k: tuple(v / name for name in names[k[0]]) for k, v in files.items()}


def same_model(tuning_df, test_time_df, name):
    """The test-time file must give the same tuning scores and the same epoch as the tuning file."""
    a = tuning_df[tuning_df["split"] == "tuning"].set_index("exam_id").sort_index()
    b = test_time_df[test_time_df["split"] == "tuning"].set_index("exam_id").sort_index()
    if not a.index.equals(b.index) or (a["prob"] - b["prob"]).abs().max() > 1e-6 \
            or set(a["epoch"]) != set(b["epoch"]):
        raise ValueError(f"{name}: the test-time file does not come from the model chosen on tuning")


def load(df, split, truth, path):
    """Scores of one split; every volume of the split exactly once, with the labels of metadata.csv."""
    df = df[df["split"] == split]
    if set(df["exam_id"]) != set(truth.index) or df["exam_id"].duplicated().any():
        raise ValueError(f"{path}: the volumes differ from the {split} split")
    df = df.set_index("exam_id").loc[truth.index]
    if not (df["label"] == truth["label"]).all():
        raise ValueError(f"{path}: the labels differ from metadata.csv")
    return df["prob"].to_numpy()


def slice_counts(folder, volume_ids):
    counts = [np.load(folder / f"{v}.npy", mmap_mode="r").shape[0] for v in volume_ids]
    return np.array(counts, dtype=float).reshape(-1, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["tuning", "test"], required=True)
    parser.add_argument("--mrnet", type=Path, required=True, help="folder with the MRNet runs")
    parser.add_argument("--elnet", type=Path, required=True, help="folder with the ELNet runs (elnet_kneemri_*)")
    parser.add_argument("--volumes", type=Path, required=True, help="folder with the prepared .npy volumes")
    parser.add_argument("--metadata", type=Path, default=KNEEMRI_DIR / "metadata.csv")
    parser.add_argument("--out", type=Path, required=True, help="folder outside the repository")
    args = parser.parse_args()
    check_outside_repo(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(SPLITS).merge(read_metadata(args.metadata)[["volume", "diagnosis", "label"]],
                                      on="volume", validate="one_to_one")
    table["volume_id"] = table["volume"].str.replace(".pck", "", regex=False)
    truth = table[table["split"] == args.split].set_index("volume_id")[["diagnosis", "label"]]
    files = variants(args.mrnet, args.elnet)
    used = [p for pair in files.values() for p in (pair if args.split == "test" else pair[:1])]

    # Each file is read once: the bytes that are fingerprinted are the bytes that are scored.
    raw = {p: p.read_bytes() for p in used}
    code = [Path(__file__), Path(__file__).parent / "metrics.py"]
    npy = sorted(args.volumes.glob("*.npy"))
    listing = "".join(f"{f.name} {f.stat().st_size}\n" for f in npy).encode()
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}" for p in [SPLITS, args.metadata, *code]]
    lines += [f"{hashlib.sha256(b).hexdigest()}  {p}" for p, b in raw.items()]
    lines.append(f"{hashlib.sha256(listing).hexdigest()}  {args.volumes} (names and sizes of {len(npy)} .npy files)")
    (args.out / "input_sha256.txt").write_text("\n".join(lines) + "\n")

    frames = {p: pd.read_csv(io.BytesIO(b)) for p, b in raw.items()}
    scores = {}
    for k, (tuning_file, test_file) in files.items():
        if args.split == "test":
            same_model(frames[tuning_file], frames[test_file], test_file)
            scores[k] = load(frames[test_file], "test", truth, test_file)
        else:
            scores[k] = load(frames[tuning_file], "tuning", truth, tuning_file)
    finetune = table[table["split"] == "finetune"]
    trivial = make_pipeline(StandardScaler(), LogisticRegression())
    trivial.fit(slice_counts(args.volumes, finetune["volume_id"]), finetune["label"])
    scores["Slice count", "-", 0, 42] = trivial.predict_proba(slice_counts(args.volumes, truth.index))[:, 1]

    subsets = {"all": truth.index == truth.index, "partial vs healthy": truth["diagnosis"].isin([0, 1]).to_numpy(),
               "complete vs healthy": truth["diagnosis"].isin([0, 2]).to_numpy()}
    rows = []
    for (model, init, percent, seed), prob in scores.items():
        for name, keep in subsets.items():
            rows.append({"model": model, "init": init, "percent": percent, "seed": seed, "volumes": name,
                         **evaluate(truth["label"].to_numpy()[keep], prob[keep])})
    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False, float_format="%.4f")

    # Comparisons fixed in advance; a difference is clear only if its 95% interval excludes 0.
    pairs = []
    for model, control in CONTROL.items():
        for p in PERCENTS:
            pairs += [((model, "stanford", p, 42), (model, control, p, 42), "Stanford start vs control"),
                      ((model, "stanford", p, 42), (model, "stanford", 0, 42), "fine-tuning vs direct test"),
                      ((model, control, p, 42), (model, "stanford", 0, 42), "control vs direct test")]
    pairs += [(("MRNet", "stanford", 10, s), ("MRNet", "imagenet", 10, s), "Stanford start vs control")
              for s in [43, 44]]
    pairs += [(("MRNet", "stanford", p, 42), ("ELNet", "stanford", p, 42), "MRNet vs ELNet") for p in [0, *PERCENTS]]
    rows = []
    for a, b, question in pairs:
        delta, low, high = paired_auc_difference(truth["label"].to_numpy(), scores[a], scores[b])
        rows.append({"question": question, "a": " ".join(map(str, a)), "b": " ".join(map(str, b)),
                     "delta_auc": delta, "low": low, "high": high, "clear_difference": low > 0 or high < 0})
    pd.DataFrame(rows).to_csv(args.out / "paired.csv", index=False, float_format="%.4f")
    print(f"{len(truth)} {args.split} volumes, {int(truth['label'].sum())} injured; outputs in {args.out}")


if __name__ == "__main__":
    main()
