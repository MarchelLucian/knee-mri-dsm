"""MRNet for ACL injury on KneeMRI: direct test of the Stanford network, fine-tuning, and the control.

--init stanford: starts from the sagittal ACL network trained on MRNet (--checkpoint).
--init imagenet: the control, the same network without the training on Stanford data.
--percent: share of the fine-tuning set used for training; 0 = no training (direct test, stanford only).

Training is the same as in src/model/train.py (loss, optimiser, augmentation, epoch with the lowest tuning loss).
The test set is read only with --predict-test, after all settings are fixed.

Usage:
    python -m src.model.finetune_kneemri --init stanford --percent 10 \\
        --checkpoint /mnt/d/knee-mri/runs/acl_sagittal_seed42/best.pt \\
        --volumes /mnt/d/knee-mri/data/KneeMRI/npy256 --out /mnt/d/knee-mri/runs_kneemri
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import KNEEMRI_DIR, NORM_MEAN, NORM_SD, SEED
from src.data.kneemri_split import KNEEMRI_SPLITS_CSV, PERCENTAGES, read_metadata
from src.model.dataset import augment
from src.model.mrnet import MRNet
from src.model.train import git_commit, make_loader, run_epoch, set_seed


class KneeMRIDataset(Dataset):
    """Prepared KneeMRI volumes. Each item: (series (slices, 3, 256, 256), label (1,), volume name)."""

    def __init__(self, folder, part, train=False):
        self.names = [Path(v).stem for v in part["volume"]]
        self.labels = part["label"].astype(np.float32).to_numpy()
        self.folder, self.train = Path(folder), train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.folder / f"{self.names[i]}.npy"))  # values 0-255
        if self.train:
            x = augment(x)
        x = (x - NORM_MEAN) / NORM_SD
        return x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous(), torch.tensor([self.labels[i]]), self.names[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", choices=["stanford", "imagenet"], required=True)
    parser.add_argument("--percent", type=int, choices=[0, *PERCENTAGES, 100], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--metadata", type=Path, default=KNEEMRI_DIR / "metadata.csv")
    parser.add_argument("--splits", type=Path, default=KNEEMRI_SPLITS_CSV)
    parser.add_argument("--volumes", type=Path, required=True, help="output folder of src.data.kneemri_volumes")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--predict-test", action="store_true", help="only for the final evaluation")
    parser.add_argument("--out", type=Path, required=True, help="folder outside the repository")
    args = parser.parse_args()
    if args.init == "stanford" and args.checkpoint is None:
        parser.error("--init stanford needs --checkpoint")
    if args.init == "imagenet" and args.percent == 0:
        parser.error("the control needs training data")

    set_seed(args.seed)
    device = "cuda"
    run_dir = args.out / f"{args.init}_{args.percent}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pt"

    table = pd.read_csv(args.splits, dtype={"exam_id": str}).merge(
        read_metadata(args.metadata)[["volume", "label"]], on="volume", validate="one_to_one")
    tuning = table[table["split"] == "tuning"]
    tuning_prevalence = float(tuning["label"].mean())
    tuning_loader = make_loader(KneeMRIDataset(args.volumes, tuning), False, args.seed, args.workers)

    model = MRNet(pretrained=args.init == "imagenet").to(device)
    if args.init == "stanford":
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))

    best = (float("nan"), 0)
    # A finished run is not trained again when only the test predictions are added.
    trained = args.percent > 0 and (run_dir / "done.json").exists()
    if args.percent > 0 and not trained:
        part = table[table["split"] == "finetune"]
        if args.percent < 100:
            part = part[part[f"ft{args.percent}"] == 1]
        prevalence = float(part["label"].mean())
        train_loader = make_loader(KneeMRIDataset(args.volumes, part, train=True), True, args.seed, args.workers)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.3, threshold=1e-4)
        info = {**{k: str(v) for k, v in vars(args).items()}, "volumes_for_training": len(part),
                "prevalence": prevalence, "git_commit": git_commit(), "torch": torch.__version__,
                "splits_md5": hashlib.md5(args.splits.read_bytes()).hexdigest()}
        (run_dir / "args.json").write_text(json.dumps(info, indent=2))
        log, best = [], (float("inf"), 0)
        for epoch in range(1, args.epochs + 1):
            start, lr = time.time(), optimizer.param_groups[0]["lr"]
            tr_loss, tr_auc, *_ = run_epoch(model, train_loader, prevalence, device, optimizer)
            tu_loss, tu_auc, *_ = run_epoch(model, tuning_loader, tuning_prevalence, device)
            scheduler.step(tu_loss)
            if tu_loss < best[0]:
                best = (tu_loss, epoch)
                torch.save(model.state_dict(), best_path)
            log.append({"epoch": epoch, "lr": lr, "train_loss": tr_loss, "train_auc": tr_auc, "tuning_loss": tu_loss,
                        "tuning_auc": tu_auc, "seconds": round(time.time() - start, 1)})
            pd.DataFrame(log).to_csv(run_dir / "log.csv", index=False, float_format="%.6g")
            print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} auc {tr_auc:.3f} | tuning loss {tu_loss:.4f} "
                  f"auc {tu_auc:.3f} | {log[-1]['seconds']:.0f} s", flush=True)
        (run_dir / "done.json").write_text(json.dumps({"tuning_loss": best[0], "epoch": best[1]}))
    if args.percent > 0:
        done = json.loads((run_dir / "done.json").read_text())
        best = (done["tuning_loss"], done["epoch"])
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    rows = []
    for split in ["tuning"] + (["test"] if args.predict_test else []):
        part = table[table["split"] == split]
        loader = make_loader(KneeMRIDataset(args.volumes, part), False, args.seed, args.workers)
        _, auc, probs, labels, names = run_epoch(model, loader, float(part["label"].mean()), device)
        rows += [{"exam_id": n, "split": split, "task": "acl", "plane": "sagittal", "prob": p, "label": int(y),
                  "seed": args.seed, "epoch": best[1]} for n, p, y in zip(names, probs, labels)]
        if split == "tuning":
            print(f"tuning auc {auc:.3f} (epoch {best[1]})")
    pd.DataFrame(rows).to_csv(run_dir / "predictions.csv", index=False, float_format="%.6f")
    print(f"outputs in {run_dir}")


if __name__ == "__main__":
    main()
