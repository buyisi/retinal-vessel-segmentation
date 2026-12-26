"""B14 final fits on all 20 labelled DRIVE images, without model selection."""
import json
from datetime import datetime

from train_baseline import B8_SIZE, BATCH, EPOCHS, GEOMETRY, SEEDS, samples, train
from drive_protocol import ROOT, THRESHOLD, TRAIN, VALID, audit
from evaluate_drive import _sha256_file

import monai
import torch


def main():
    ids = TRAIN + VALID
    if ids != tuple(range(21, 41)):
        raise ValueError("B14 requires the 20 DRIVE training images")
    if audit() != json.loads((ROOT / "outputs/E01/split.json").read_text(encoding="utf8")):
        raise ValueError("Data changed since E01")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    out = ROOT / "models/B14" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    cfg = dict(training=ids, validation=[], architecture="B11 residual U-Net", seeds=SEEDS,
               model_size=B8_SIZE, geometry=GEOMETRY, epochs=EPOCHS, batch=BATCH,
               threshold=THRESHOLD, optimizer="Adam lr=0.001 wd=5e-5", loss="BCE full image",
               selection="fixed final epoch", device=str(device), torch=torch.__version__,
               monai=monai.__version__)
    (out / "protocol.json").write_text(json.dumps(cfg, indent=2))
    xs, ys = [torch.stack(group) for group in zip(*samples(ids, device, True, size=B8_SIZE))]
    members = []
    for seed in SEEDS:
        print(f"seed={seed}", flush=True)
        folder = out / str(seed)
        train(seed, folder, device, xs, ys, None, geometry=True, final_only=True)
        path = folder / "final.pth"
        members.append(dict(seed=seed, weights=path.relative_to(out).as_posix(), sha256=_sha256_file(path)))
    (out / "members.json").write_text(json.dumps(members, indent=2))
    print("Completed final fits", flush=True)


if __name__ == "__main__":
    main()
