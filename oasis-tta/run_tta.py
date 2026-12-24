#!/usr/bin/env python
"""Run one method over one continual missing-modality stream.

    python run_tta.py --method oasis --stream ssa
    python run_tta.py --method tent  --stream cross --device cuda:1
    python run_tta.py --method oasis --stream mets --set lr=5e-5 ema=0.995

The method sees the volumes one by one (batch size 1) and is never reset.
Labels are used only to score each prediction after it has been made.
"""
import argparse
import ast

import numpy as np
import torch

from oasis_tta import CHECKPOINTS, MANIFESTS, RESULTS
from oasis_tta.baselines import BASELINES
from oasis_tta.data import STREAMS, StreamDataset
from oasis_tta.metrics import region_metrics, write_results
from oasis_tta.oasis import OASIS

METHODS = {"oasis": OASIS, **BASELINES}


def parse_overrides(items):
    overrides = {}
    for item in items:
        key, _, value = item.partition("=")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return overrides


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--stream", required=True,
                    help=f"one of {sorted(STREAMS)}, or manifest names joined by '+'")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                    help="override hyper-parameters of the method (see its HPARAMS)")
    ap.add_argument("--manifests", default=MANIFESTS)
    ap.add_argument("--source_ckpt", default=CHECKPOINTS / "source" / "best.pth")
    ap.add_argument("--cmir_ckpt", default=CHECKPOINTS / "cmir" / "best.pth")
    ap.add_argument("--presence_ckpt", default=CHECKPOINTS / "presence" / "calibrator.npz")
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--tag", default=None, help="result prefix (default: <method>_<stream>)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--patch", type=int, nargs=3, default=[128, 128, 128], help="adaptation patch")
    ap.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128], help="sliding window")
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--sw_batch_size", type=int, default=4)
    ap.add_argument("--thr", type=float, default=0.5, help="binarisation threshold")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--limit", type=int, default=0, help="only the first N steps (debugging)")
    ap.add_argument("--no_hd95", action="store_true", help="skip HD95 (faster)")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--cudnn", action="store_true",
                    help="enable cuDNN; it is off by default, as in the reported runs")
    args = ap.parse_args()

    torch.backends.cudnn.enabled = args.cudnn
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    stream = StreamDataset(args.stream, args.manifests)
    if args.limit:
        stream.plan = stream.plan[:args.limit]
    method = METHODS[args.method](args, device, parse_overrides(args.set))
    tag = args.tag or f"{args.method}_{args.stream}"
    print(f"[{tag}] {len(stream)} steps on {device}, continual, no reset; "
          f"hyper-parameters: {vars(method.hp)}", flush=True)

    records = []
    for step in range(len(stream)):
        sample = stream[step]
        pred = method.step(sample)
        records.append({
            **{k: sample[k] for k in ("step", "segment", "subject_id", "state_code", "n_missing")},
            "metrics": region_metrics(pred, sample["label"], use_hd95=not args.no_hd95),
        })
        if (step + 1) % args.log_every == 0:
            print(f"  {step + 1}/{len(stream)} {method.stats()}", flush=True)
    write_results(records, args.out, tag)


if __name__ == "__main__":
    main()
