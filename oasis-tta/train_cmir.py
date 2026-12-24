#!/usr/bin/env python
"""Train the CMIR completion network G on complete-input source data.

Self-supervised, no segmentation label: each step hides one to three random
sequences of a source patch and G reconstructs all four from the zero-filled
patch and the availability mask. The L1 loss weights hidden sequences 1.0
and visible ones 0.1.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from oasis_tta import CHECKPOINTS, MANIFESTS
from oasis_tta.common import sliding_window
from oasis_tta.data import SourceDataset
from oasis_tta.models import build_cmir
from oasis_tta.states import all_states, n_missing

STATES = all_states()


def sample_state(rng):
    """A random incomplete state, biased towards two or three missing sequences."""
    missing = rng.choice([1, 1, 2, 2, 2, 3, 3])
    candidates = [s for s in STATES if n_missing(s) == missing]
    return np.array(candidates[rng.randint(len(candidates))], dtype=np.float32)


def random_crop(image, size, rng, brain_prob=0.8):
    _, H, W, D = image.shape
    ph, pw, pd = [min(s, d) for s, d in zip(size, (H, W, D))]
    brain = np.argwhere(np.abs(image).sum(0) > 0)
    if len(brain) and rng.random() < brain_prob:
        c = brain[rng.randint(len(brain))]
        h0 = int(np.clip(c[0] - ph // 2, 0, H - ph))
        w0 = int(np.clip(c[1] - pw // 2, 0, W - pw))
        d0 = int(np.clip(c[2] - pd // 2, 0, D - pd))
    else:
        h0, w0, d0 = rng.randint(H - ph + 1), rng.randint(W - pw + 1), rng.randint(D - pd + 1)
    return image[:, h0:h0 + ph, w0:w0 + pw, d0:d0 + pd]


class MaskedPatches(Dataset):
    """(G input [8,...], complete patch [4,...], availability [4])."""

    def __init__(self, cases, patch, seed):
        self.cases, self.patch = cases, patch
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        full = random_crop(self.cases[index]["image"].numpy(), self.patch, self.rng)
        for axis in (1, 2, 3):
            if self.rng.random() < 0.5:
                full = np.flip(full, axis)
        full = np.ascontiguousarray(full)
        state = sample_state(self.rng)
        mask = state.reshape(4, 1, 1, 1)
        inputs = np.concatenate([full * mask, np.broadcast_to(mask, full.shape)], axis=0)
        return (torch.from_numpy(np.ascontiguousarray(inputs)).float(),
                torch.from_numpy(full).float(), torch.from_numpy(state).float())


def reconstruction_loss(pred, target, state):
    weight = torch.ones_like(target)
    for c in range(4):
        weight[:, c] = torch.where(state[:, c].view(-1, 1, 1, 1) > 0, 0.1 * weight[:, c], weight[:, c])
    return (weight * (pred - target).abs()).sum() / weight.sum().clamp_min(1.0)


@torch.no_grad()
def validate(G, loader, device, roi, rng):
    """Mean L1 error on the hidden sequences of the validation volumes."""
    G.eval()
    errors = []
    for sample in loader:
        full = sample["image"][0].to(device)
        mask = torch.from_numpy(sample_state(rng)).to(device).view(4, 1, 1, 1)
        inputs = torch.cat([full * mask, mask.expand_as(full)], dim=0)
        hidden = (mask < 0.5).float().expand_as(full)
        error = ((sliding_window(G, inputs, roi, 0.25, 2) - full).abs() * hidden).sum()
        errors.append((error / hidden.sum().clamp_min(1.0)).item())
    G.train()
    return float(np.mean(errors))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=MANIFESTS / "gli_train.csv")
    ap.add_argument("--val", default=MANIFESTS / "gli_val.csv")
    ap.add_argument("--out", default=CHECKPOINTS / "cmir")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--patch", type=int, nargs=3, default=[128, 128, 128])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_iters", type=int, default=20000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--cudnn", action="store_true", help="enable cuDNN (off by default)")
    args = ap.parse_args()

    torch.backends.cudnn.enabled = args.cudnn
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = device.type == "cuda"

    train_cases = SourceDataset(args.train, with_label=False)
    val_cases = SourceDataset(args.val, with_label=False)
    train_loader = DataLoader(MaskedPatches(train_cases, tuple(args.patch), args.seed),
                              batch_size=args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_cases, batch_size=1, shuffle=False, num_workers=min(2, args.workers))

    G = build_cmir().to(device)
    opt = torch.optim.Adam(G.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    val_rng = np.random.RandomState(0)
    print(f"[cmir] {len(train_cases)} train / {len(val_cases)} val cases on {device}", flush=True)

    step, best, start = 0, float("inf"), time.time()
    G.train()
    while step < args.max_iters:
        for inputs, full, state in train_loader:
            inputs, full = inputs.to(device, non_blocking=True), full.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = reconstruction_loss(G(inputs), full, state.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 50 == 0:
                print(f"  step {step:6d}/{args.max_iters}  L1 {loss.item():.4f}  "
                      f"{(time.time() - start) / step:.2f}s/step", flush=True)
            if step % args.val_every == 0 or step == args.max_iters:
                error = validate(G, val_loader, device, tuple(args.patch), val_rng)
                print(f"  [val] step {step}: L1 on hidden sequences {error:.4f}", flush=True)
                torch.save(G.state_dict(), out / "last.pth")
                if error < best:
                    best = error
                    torch.save(G.state_dict(), out / "best.pth")
            if step >= args.max_iters:
                break
    print(f"[cmir] done, best validation L1 {best:.4f} -> {out / 'best.pth'}", flush=True)


if __name__ == "__main__":
    main()
