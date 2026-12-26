"""Protocol V1.1: fixed split and original-resolution scoring."""
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/DRIVE/training"
SIZE = (512, 512)
THRESHOLD = 0.35
TRAIN = tuple(range(21, 31))
VALID = tuple(range(31, 41))


def pairs(ids):
    for i in ids:
        yield (str(i), DATA / f"images/{i}_training.tif",
               DATA / f"1st_manual/{i}_manual1.gif", DATA / f"mask/{i}_training_mask.gif")


def mask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) >= 128


def audit():
    rows = []
    seen = set()
    for idx, image, label, fov in pairs(TRAIN + VALID):
        with Image.open(image) as im:
            rgb = np.asarray(im.convert("RGB"))
        digest = hashlib.sha256(rgb.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate image {idx}")
        seen.add(digest)
        for path in (label, fov):
            with Image.open(path) as im:
                if im.size != rgb.shape[1::-1] or set(im.convert("L").getdata()) != {0, 255}:
                    raise ValueError(f"Invalid mask {path.name}")
        y, valid = mask(label), mask(fov)
        if not (y & valid).any():
            raise ValueError(f"No vessel inside FOV {idx}")
        rows.append(dict(id=idx, split="train" if int(idx) in TRAIN else "validation",
                         size=list(rgb.shape[1::-1]), outside=int((y & ~valid).sum()),
                         hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (image, label, fov)}))
    return rows


def input_tensor(image, size=SIZE):
    import torch
    rgb = image.convert("RGB").resize(size, Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255).permute(2, 0, 1)


def restore(probability, size):
    return np.asarray(Image.fromarray(probability.astype(np.float32)).resize(
        size, Image.Resampling.BILINEAR))


def binary(probability, threshold=THRESHOLD):
    return probability >= threshold


if __name__ == "__main__":
    rows = audit()
    out = ROOT / "outputs/E01"
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(len(rows), "pairs", {tuple(r["size"]) for r in rows},
          "outside FOV:", sum(r["outside"] for r in rows))
