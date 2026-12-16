"""Read the KneeMRI volumes and prepare them in the same way for every model.

Steps: min-max scaling of the whole volume to 0-255 (the volumes are 12-bit), as in the authors' code of
MRNet for KneeMRI (Bien et al., 2018, S1), then every slice is resized to 256 x 256, the slice size of MRNet.
The authors crop the central 224 x 224 pixels instead. The normalisation (x - 58.09) / 49.73 is applied later,
in the dataset, as for MRNet.

The prepared volumes are saved once as .npy files (slices, 256, 256), float32, outside the repository.

Usage:
    python -m src.data.kneemri_volumes --out /mnt/d/knee-mri/data/KneeMRI/npy256
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import KNEEMRI_DIR

SIZE = 256


class ArrayUnpickler(pickle.Unpickler):
    """Opens pickle files that hold only a numpy array; anything else is refused (a pickle can run code)."""

    ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
               ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
               ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"not allowed in a volume file: {module}.{name}")
        return super().find_class(module, name)


def read_volume(path):
    """Raw volume (slices, height, width) from a .pck file."""
    with open(path, "rb") as f:
        volume = np.asarray(ArrayUnpickler(f, encoding="latin1").load())
    if volume.ndim != 3:
        raise ValueError(f"{path}: expected 3 dimensions, found shape {volume.shape}")
    return volume


def prepare(volume):
    """Min-max scaling of the volume to 0-255, then 256 x 256 slices. Returns float32 (slices, 256, 256)."""
    x = volume.astype(np.float32)
    low, high = x.min(), x.max()
    if high <= low:
        raise ValueError("constant volume")
    x = torch.from_numpy((x - low) / (high - low) * 255.0)
    x = F.interpolate(x[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
    return x[:, 0].numpy()


def find_volumes(folder):
    """{file name: path} of all .pck volumes below a folder."""
    paths = {}
    for path in sorted(Path(folder).rglob("*.pck")):
        if path.name == "example.pck":
            continue
        if path.name in paths:
            raise ValueError(f"the volume {path.name} is in two folders")
        paths[path.name] = path
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=KNEEMRI_DIR)
    parser.add_argument("--out", type=Path, required=True, help="folder outside the repository")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    volumes = find_volumes(args.data)
    for name, path in volumes.items():
        np.save(args.out / f"{Path(name).stem}.npy", prepare(read_volume(path)))
    print(f"{len(volumes)} volumes written to {args.out}")


if __name__ == "__main__":
    main()
