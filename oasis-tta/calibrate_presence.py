#!/usr/bin/env python
"""Fit the region-presence calibrator h on the source validation split.

The 15-state stream is simulated on source validation cases. For every step
the frozen raw / completed predictions and their fusion give one feature
vector per region, and the label says whether the region is present. One
class-balanced logistic model per region is fitted on these features. No
target image or label is used.
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from oasis_tta import CHECKPOINTS, MANIFESTS
from oasis_tta.common import sliding_window
from oasis_tta.data import StreamDataset
from oasis_tta.models import build_cmir, build_segmenter, freeze, load_weights
from oasis_tta.oasis import complete, region_fuse
from oasis_tta.presence import extract_features, fit_calibrator


@torch.no_grad()
def collect(args, device):
    stream = StreamDataset(args.stream, args.manifests)
    anchor = freeze(load_weights(build_segmenter(), args.source_ckpt, device))
    cmir = freeze(load_weights(build_cmir(), args.cmir_ckpt, device))
    infer = partial(sliding_window, roi=tuple(args.roi), overlap=args.overlap,
                    sw_batch_size=args.sw_batch_size)
    features, labels = [], []
    for step in range(len(stream)):
        sample = stream[step]
        x = sample["image"].to(device)
        state = sample["mask"].to(device)
        brain = (x.abs().sum(0) > 0).float()
        p_cmp = torch.sigmoid(infer(anchor, complete(cmir, x, state.view(4, 1, 1, 1), infer)))
        p_raw = torch.sigmoid(infer(anchor, x))
        p_ref = region_fuse(p_cmp, p_raw, brain, args.fuse_k)
        features.append(extract_features(p_cmp, p_raw, p_ref, state, brain))
        labels.append((sample["label"].reshape(3, -1).sum(1) > 0).numpy().astype(np.float32))
        if (step + 1) % args.log_every == 0:
            print(f"  {step + 1}/{len(stream)}", flush=True)
    return np.stack(features), np.stack(labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stream", default="gli_val", help="source validation manifest")
    ap.add_argument("--manifests", default=MANIFESTS)
    ap.add_argument("--source_ckpt", default=CHECKPOINTS / "source" / "best.pth")
    ap.add_argument("--cmir_ckpt", default=CHECKPOINTS / "cmir" / "best.pth")
    ap.add_argument("--out", default=CHECKPOINTS / "presence" / "calibrator.npz")
    ap.add_argument("--features", default=None,
                    help="cache of the collected features (default: features.npz next to --out)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128])
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--sw_batch_size", type=int, default=4)
    ap.add_argument("--fuse_k", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--cudnn", action="store_true", help="enable cuDNN (off by default)")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(args.features) if args.features else out.with_name("features.npz")
    if cache.exists():
        data = np.load(cache)
        features, labels = data["features"], data["labels"]
        print(f"[presence] reusing {len(features)} feature rows from {cache}")
    else:
        torch.backends.cudnn.enabled = args.cudnn
        features, labels = collect(args, torch.device(args.device))
        np.savez_compressed(cache, features=features, labels=labels)

    calibrator = fit_calibrator(features, labels, args.seed, args.epochs)
    np.savez_compressed(out, **calibrator)
    for region, present, threshold in zip(("ET", "TC", "WT"), labels.sum(0), calibrator["threshold"]):
        print(f"  {region}: present in {int(present)}/{len(labels)} steps, threshold {threshold:.3f}")
    print(f"[presence] calibrator -> {out}")


if __name__ == "__main__":
    main()
