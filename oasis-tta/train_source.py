#!/usr/bin/env python
"""Train the source segmenter on complete-input adult glioma (BraTS-GLI).

3D U-Net with three sigmoid region outputs (ET, TC, WT), Dice + BCE loss,
random 128^3 patches with tumour oversampling and flips, SGD with polynomial
decay, sliding-window validation on the source validation split. The model
never sees a missing sequence.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from monai.losses import DiceLoss
from torch.utils.data import DataLoader, Dataset

from oasis_tta import CHECKPOINTS, MANIFESTS
from oasis_tta.common import sliding_window
from oasis_tta.data import SourceDataset
from oasis_tta.models import build_segmenter


def random_crop(image, label, size, tumour_prob=0.7):
    """Crop to `size`; with probability `tumour_prob` centre on a whole-tumour voxel."""
    _, H, W, D = image.shape
    ph, pw, pd = [min(s, d) for s, d in zip(size, (H, W, D))]
    tumour = np.argwhere(label[2] > 0) if np.random.random() < tumour_prob else []
    if len(tumour):
        c = tumour[np.random.randint(len(tumour))]
        h0 = int(np.clip(c[0] - ph // 2, 0, H - ph))
        w0 = int(np.clip(c[1] - pw // 2, 0, W - pw))
        d0 = int(np.clip(c[2] - pd // 2, 0, D - pd))
    else:
        h0, w0, d0 = (np.random.randint(H - ph + 1), np.random.randint(W - pw + 1),
                      np.random.randint(D - pd + 1))
    window = (slice(None), slice(h0, h0 + ph), slice(w0, w0 + pw), slice(d0, d0 + pd))
    return image[window], label[window]


class TrainPatches(Dataset):
    def __init__(self, cases, patch):
        self.cases, self.patch = cases, patch

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        sample = self.cases[index]
        image, label = random_crop(sample["image"].numpy(), sample["label"].numpy(), self.patch)
        for axis in (1, 2, 3):
            if np.random.random() < 0.5:
                image, label = np.flip(image, axis), np.flip(label, axis)
        return (torch.from_numpy(np.ascontiguousarray(image)).float(),
                torch.from_numpy(np.ascontiguousarray(label)).float())


@torch.no_grad()
def validate(model, loader, device, roi):
    """Mean Dice per region (ET, TC, WT) over the validation cases."""
    model.eval()
    dices = []
    for sample in loader:
        label = sample["label"][0].to(device)
        logits = sliding_window(model, sample["image"][0].to(device), roi, 0.5, 2)
        pred = (torch.sigmoid(logits) > 0.5).float()
        dices.append([((2 * (pred[c] * label[c]).sum() + 1e-6)
                       / (pred[c].sum() + label[c].sum() + 1e-6)).item() for c in range(3)])
    model.train()
    return np.array(dices).mean(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=MANIFESTS / "gli_train.csv")
    ap.add_argument("--val", default=MANIFESTS / "gli_val.csv")
    ap.add_argument("--out", default=CHECKPOINTS / "source")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--patch", type=int, nargs=3, default=[128, 128, 128])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--max_iters", type=int, default=25000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--cudnn", action="store_true", help="enable cuDNN (off by default)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.enabled = args.cudnn
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = device.type == "cuda"

    train_cases, val_cases = SourceDataset(args.train), SourceDataset(args.val)
    train_loader = DataLoader(TrainPatches(train_cases, tuple(args.patch)), batch_size=args.batch,
                              shuffle=True, num_workers=args.workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_cases, batch_size=1, shuffle=False, num_workers=min(4, args.workers))

    model = build_segmenter().to(device)
    dice_loss, bce = DiceLoss(sigmoid=True), nn.BCEWithLogitsLoss()
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"[source] {len(train_cases)} train / {len(val_cases)} val cases on {device}", flush=True)

    step, best, start = 0, -1.0, time.time()
    model.train()
    while step < args.max_iters:
        for image, label in train_loader:
            image, label = image.to(device, non_blocking=True), label.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(image)
                loss = dice_loss(logits, label) + bce(logits, label)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            lr = args.lr * (1 - step / args.max_iters) ** 0.9  # polynomial decay
            for group in opt.param_groups:
                group["lr"] = lr
            step += 1
            if step % 50 == 0:
                print(f"  step {step:6d}/{args.max_iters}  loss {loss.item():.4f}  lr {lr:.5f}  "
                      f"{(time.time() - start) / step:.2f}s/step", flush=True)
            if step % args.val_every == 0 or step == args.max_iters:
                dice = validate(model, val_loader, device, tuple(args.patch))
                print(f"  [val] step {step}: Dice ET/TC/WT = {dice[0]:.4f}/{dice[1]:.4f}/"
                      f"{dice[2]:.4f}, mean {dice.mean():.4f}", flush=True)
                torch.save(model.state_dict(), out / "last.pth")
                if dice.mean() > best:
                    best = dice.mean()
                    torch.save(model.state_dict(), out / "best.pth")
            if step >= args.max_iters:
                break
    print(f"[source] done, best validation Dice {best:.4f} -> {out / 'best.pth'}", flush=True)


if __name__ == "__main__":
    main()
