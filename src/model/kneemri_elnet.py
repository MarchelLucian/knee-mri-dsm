"""ELNet on KneeMRI (Milestone 3): test without retraining, fine-tuning, and training from scratch.

Three experiments, all on the ACL task and the sagittal plane (the only plane of KneeMRI):
  --init stanford --subset 0     the ELNet trained on MRNet (sagittal) is applied to KneeMRI as it is
  --init stanford --subset 10    that ELNet is fine-tuned on 10% (25%, 50%, 100%) of the KneeMRI fine-tune volumes
  --init scratch  --subset 10    control: a new ELNet is trained only on the same KneeMRI volumes
Fine-tuning and control use the same settings (Adam, lr 3e-5, 200 epochs, minority oversampling): they differ
only in the starting point. When fine-tuning, the model before fine-tuning (epoch 0) is also a candidate.

Rules agreed for Milestone 3: training only on the ft10 / ft25 / ft50 volumes (100% = all fine-tune volumes) of data/kneemri_splits.csv; the
epoch with the lowest weighted BCE on the tuning volumes is kept (weights p for negatives, 1 - p for positives);
the test volumes are not predicted unless --predict-test is given, which is done once, for the final evaluation.
Scores are per volume (exam_id = volume name, e.g. 580637-5). Label: aclDiagnosis > 0 in metadata.csv.

Input: the .npy volumes written by src.data.kneemri_volumes (0-255, 256x256 slices); the normalisation
(x - 58.09) / 49.73 is applied once, after augmentation, as in train_elnet.py.

Usage:
    python -m src.model.kneemri_elnet --npy D:/CD/M2/data/KneeMRI/npy256 --init stanford --subset 0 --weights D:/CD/runs/elnet_acl_sagittal_seed42/best.pt --out D:/CD/runs
    python -m src.model.kneemri_elnet --init stanford --subset 25 --weights ... --out D:/CD/runs
    python -m src.model.kneemri_elnet --init scratch --subset 25 --out D:/CD/runs
    add --smoke 30 for a quick check on 30 fine-tune and 30 tuning volumes: it shows only losses and times
    add --predict-test only for the final evaluation: no training, the chosen model (best.pt of the run) predicts
    the tuning and test volumes into predictions_test.csv; no metric is computed on the test set
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from src.config import KNEEMRI_DIR, NORM_MEAN, NORM_SD, ROOT, SEED
from src.model.elnet import ELNet, count_parameters
from src.model.train_elnet import make_loader, run_epoch, set_seed

KNEEMRI_SPLITS_CSV = ROOT / "data" / "kneemri_splits.csv"
NOT_FINETUNE = {"tuning", "test", "excluded"}


def volume_table(splits_csv, metadata_csv):
    """One row per volume: volume_id, split, ft10, ft25, ft50, label (aclDiagnosis > 0)."""
    splits = pd.read_csv(splits_csv)
    meta = pd.read_csv(metadata_csv)
    labels = pd.DataFrame({"volume": meta["volumeFilename"].str.strip(), "label": (meta["aclDiagnosis"] > 0).astype(int)})
    df = splits.merge(labels, on="volume", how="left", validate="one_to_one")
    if df["label"].isna().any():
        raise ValueError("some volumes of the split file are not in metadata.csv")
    df["volume_id"] = df["volume"].str.replace(".pck", "", regex=False)
    return df[df["split"] != "excluded"].reset_index(drop=True)


class KneeMRIVolumes(Dataset):
    """KneeMRI volumes (rows of volume_table). Each item: (series (slices, 1, H, W), label (1,), volume_id)."""

    def __init__(self, folder, part, train=False):
        part = part.reset_index(drop=True)
        self.paths = [folder / f"{v}.npy" for v in part["volume_id"]]
        self.labels = part["label"].astype(np.float32).to_numpy()
        self.volume_ids = part["volume_id"].tolist()
        self.train = train

    def __len__(self):
        return len(self.paths)

    @staticmethod
    def augment(x):
        """ELNet augmentation (sagittal plane: no 90-degree rotations), the same for all slices."""
        angle = random.uniform(-10, 10)
        shift = [random.randint(-25, 25), random.randint(-25, 25)]
        x = TF.affine(x, angle=angle, translate=shift, scale=random.uniform(0.9, 1.1), shear=[0.0, 0.0],
                      interpolation=InterpolationMode.BILINEAR, fill=0.0)
        return TF.horizontal_flip(x) if random.random() < 0.5 else x

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i]).astype(np.float32))  # (slices, H, W), 0-255
        if not self.train:  # training items stay 0-255: run_epoch augments and normalises them on the GPU
            x = (x - NORM_MEAN) / NORM_SD
        return x.unsqueeze(1), torch.tensor([self.labels[i]]), self.volume_ids[i]

    def prevalence(self):
        return float(self.labels.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", choices=["stanford", "scratch"], required=True)
    parser.add_argument("--subset", type=int, choices=[0, 10, 25, 50, 100], required=True,
                        help="percent of the fine-tune volumes used for training (0 = no training)")
    parser.add_argument("--weights", type=Path, help="best.pt of the ELNet trained on MRNet, sagittal ACL")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--npy", type=Path, required=True, help="folder with the prepared .npy volumes")
    parser.add_argument("--metadata", type=Path, default=KNEEMRI_DIR / "metadata.csv")
    parser.add_argument("--splits", type=Path, default=KNEEMRI_SPLITS_CSV)
    parser.add_argument("--smoke", type=int, default=0, help="quick check on N volumes, no AUC shown")
    parser.add_argument("--predict-test", action="store_true",
                        help="final evaluation only: load the run's best.pt (no training) and predict tuning and test")
    parser.add_argument("--out", type=Path, required=True, help="folder outside the repository")
    a = parser.parse_args()
    if a.init == "stanford" and a.weights is None:
        parser.error("--weights is needed with --init stanford")
    if a.init == "scratch" and a.subset == 0:
        parser.error("--init scratch needs a subset > 0")
    epochs, lr = a.epochs, a.lr

    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = volume_table(a.splits, a.metadata)
    pool = table[table["split"] == "finetune"]
    ft_part = (pool if a.subset == 100 else pool[pool[f"ft{a.subset}"] == 1]) if a.subset else table.iloc[0:0]
    tuning_part = table[table["split"] == "tuning"]
    test_part = table[table["split"] == "test"]

    name = f"elnet_kneemri_{a.init}_ft{a.subset}_seed{a.seed}" + ("_smoke" if a.smoke else "")
    run = a.out / name
    run.mkdir(parents=True, exist_ok=True)
    sets = {"finetune": KneeMRIVolumes(a.npy, ft_part, train=True), "tuning": KneeMRIVolumes(a.npy, tuning_part)}
    if a.smoke:
        for k, ds in sets.items():
            keep = slice(0, a.smoke)
            ds.paths, ds.labels, ds.volume_ids = ds.paths[keep], ds.labels[keep], ds.volume_ids[keep]

    model = ELNet(4, "layer").to(device)
    if a.init == "stanford":
        model.load_state_dict(torch.load(a.weights, map_location=device))
    info = {**{k: str(v) for k, v in vars(a).items()}, "epochs": epochs, "lr": lr,
            "finetune_volumes": len(sets["finetune"]),
            "tuning_volumes": len(sets["tuning"]), "parameters": count_parameters(model)}
    if not a.predict_test:  # keep the training run's settings file
        (run / "args.json").write_text(json.dumps(info, indent=2))
    print(f"ELNet {a.init}, {a.subset}% subset: {len(sets['finetune'])} fine-tune volumes, "
          f"{len(sets['tuning'])} tuning volumes", flush=True)

    tuning_loader = make_loader(sets["tuning"], a.seed, a.workers)
    prev_tu = sets["tuning"].prevalence()
    if a.predict_test and a.subset:  # use the model chosen in the training run, do not train again
        if not (run / "best.pt").exists():
            raise FileNotFoundError(f"{run / 'best.pt'} not found: run the training first")
        model.load_state_dict(torch.load(run / "best.pt", map_location=device))
        log = pd.read_csv(run / "log.csv")
        chosen = int(log.loc[log["tuning_loss"].idxmin(), "epoch"])
    elif a.subset:
        ds = sets["finetune"]
        n_pos = float(ds.labels.sum())
        w = np.where(ds.labels > 0.5, 1.0 / max(n_pos, 1), 1.0 / max(len(ds) - n_pos, 1))
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(ds),
                                        replacement=True, generator=torch.Generator().manual_seed(a.seed))
        train_loader = make_loader(ds, a.seed, a.workers, sampler)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        best, log = (float("inf"), 0), []
        if a.init == "stanford":  # epoch 0 = the model before fine-tuning, so it can also be kept
            tu_loss, tu_auc, *_ = run_epoch(model, tuning_loader, prev_tu, device)
            tu_auc = float("nan") if a.smoke else tu_auc
            best = (tu_loss, 0)
            torch.save(model.state_dict(), run / "best.pt")
            log.append({"epoch": 0, "train_loss": np.nan, "train_auc": np.nan, "tuning_loss": tu_loss, "tuning_auc": tu_auc})
            print(f"epoch   0 | tuning loss {tu_loss:.4f} auc {tu_auc:.3f} (before fine-tuning)", flush=True)
        for ep in range(1, epochs + 1):
            t0 = time.time()
            # the training volumes come as 0-255; run_epoch augments and normalises them on the device
            tr_loss, tr_auc, *_ = run_epoch(model, train_loader, ds.prevalence(), device, optimizer,
                                            gpu_augment=ds.augment)
            tu_loss, tu_auc, *_ = run_epoch(model, tuning_loader, prev_tu, device)
            if a.smoke:  # the temporary split may share exams with the real test set: show no AUC
                tr_auc = tu_auc = float("nan")
            if tu_loss < best[0]:
                best = (tu_loss, ep)
                torch.save(model.state_dict(), run / "best.pt")
            log.append({"epoch": ep, "train_loss": tr_loss, "train_auc": tr_auc, "tuning_loss": tu_loss, "tuning_auc": tu_auc})
            pd.DataFrame(log).to_csv(run / "log.csv", index=False, float_format="%.6g")
            print(f"epoch {ep:3d} | train loss {tr_loss:.4f} auc {tr_auc:.3f} | tuning loss {tu_loss:.4f} "
                  f"auc {tu_auc:.3f} | {time.time() - t0:.0f} s", flush=True)
        model.load_state_dict(torch.load(run / "best.pt", map_location=device))
        chosen = best[1]
        if chosen > 0 and chosen > epochs - 5:
            print(f"NOTE: the chosen epoch {chosen} is among the last 5: rerun with more --epochs")
    else:
        chosen = 0

    rows = []
    parts = ["tuning"] + (["test"] if a.predict_test and not a.smoke else [])
    for split in parts:
        ds = sets["tuning"] if split == "tuning" else KneeMRIVolumes(a.npy, test_part)
        _, _, p, y, vids = run_epoch(model, make_loader(ds, a.seed, a.workers), ds.prevalence() or 0.5, device)
        rows += [{"exam_id": v, "split": split, "prob": pi, "label": int(yi)} for v, pi, yi in zip(vids, p, y)]
    exams = pd.DataFrame(rows).assign(task="acl", plane="sagittal", seed=a.seed, model="ELNet", init=a.init,
                                      subset_pct=a.subset, finetune_volumes=len(sets["finetune"]), epoch=chosen)
    out_csv = run / ("predictions_test.csv" if a.predict_test else "predictions.csv")
    exams.to_csv(out_csv, index=False, float_format="%.6f")
    tu = exams[exams.split == "tuning"]
    auc = "hidden in a smoke run" if a.smoke else f"{roc_auc_score(tu.label, tu.prob):.3f}"
    print(f"chosen epoch {chosen}; tuning AUC (volumes) {auc}; outputs in {run}")


if __name__ == "__main__":
    main()
