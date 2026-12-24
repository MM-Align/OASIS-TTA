"""Dice / sensitivity / HD95 per region and the 15-state result tables.

HD95 convention: 0 when prediction and label are both empty, HD_MAX when
exactly one of them is empty; every case counts. AVG15 is the mean over the
15 states of the per-state means, each macro-averaged over ET / TC / WT.
"""
import collections
import csv
from pathlib import Path

import numpy as np
from monai.metrics import compute_hausdorff_distance

from .data import REGIONS
from .states import all_states, n_missing, state_name, state_to_code

HD_MAX = 373.13  # mm, BraTS penalty for a missed or spurious region


def region_metrics(pred, label, use_hd95=True):
    """pred, label: binary [3,H,W,D] (cpu). Returns {region: (dice, sensitivity, hd95)}."""
    out = {}
    for i, region in enumerate(REGIONS):
        p, g = pred[i], label[i]
        ps, gs = p.sum(), g.sum()
        tp = (p * g).sum()
        dice = float((2 * tp + 1e-6) / (ps + gs + 1e-6))
        sens = float((tp + 1e-6) / (gs + 1e-6))
        if not use_hd95 or (ps == 0 and gs == 0):
            hd = 0.0
        elif ps == 0 or gs == 0:
            hd = HD_MAX
        else:
            hd = compute_hausdorff_distance(p[None, None], g[None, None],
                                            include_background=True, percentile=95).item()
            if not np.isfinite(hd):
                hd = HD_MAX
        out[region] = (dice, sens, hd)
    return out


def state_table(records):
    """Per-state macro Dice (%), sensitivity (%) and HD95 (mm) of a list of records."""
    by_state = collections.defaultdict(list)
    for record in records:
        by_state[record["state_code"]].append(record["metrics"])
    rows = []
    for state in all_states():
        cases = by_state.get(state_to_code(state))
        if cases:
            dice, sens, hd = (np.mean([[m[r][k] for r in REGIONS] for m in cases])
                              for k in range(3))
            rows.append((state_to_code(state), n_missing(state), state_name(state),
                         100 * dice, 100 * sens, hd, len(cases)))
    return rows


def write_results(records, out_dir, tag):
    """Write <tag>_percase.csv, <tag>_table.csv and, for multi-block streams,
    <tag>_segments.csv (one AVG15 row per cohort block)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"{tag}_percase.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "segment", "subject_id", "state_code", "n_missing"]
                        + [f"{m}_{r}" for r in REGIONS for m in ("dice", "sens", "hd95")])
        for rec in records:
            row = [rec["step"], rec["segment"], rec["subject_id"],
                   rec["state_code"], rec["n_missing"]]
            for r in REGIONS:
                dice, sens, hd = rec["metrics"][r]
                row += [f"{dice:.4f}", f"{sens:.4f}", f"{hd:.2f}"]
            writer.writerow(row)

    rows = state_table(records)
    values = np.array([row[3:6] for row in rows])
    print(f"\n=== {tag} (Dice % / Sens % / HD95 mm, macro over ET, TC, WT) ===")
    print(f"{'state':>7} {'#miss':>5} {'name':<18} {'Dice':>7} {'Sens':>7} {'HD95':>8} {'n':>5}")
    with open(out_dir / f"{tag}_table.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["state_code", "n_missing", "name", "Dice", "Sens", "HD95", "n_cases"])

        def emit(code, missing, name, metrics, count):
            dice, sens, hd = metrics
            print(f"{code:>7} {missing!s:>5} {name:<18} {dice:7.2f} {sens:7.2f} {hd:8.2f} {count!s:>5}")
            writer.writerow([code, missing, name, f"{dice:.2f}", f"{sens:.2f}", f"{hd:.2f}", count])

        for code, missing, name, dice, sens, hd, count in rows:
            emit(code, missing, name, (dice, sens, hd), count)
        emit("AVG15", "", "over 15 states", values.mean(0), "")
        for k in range(4):
            subset = np.array([row[3:6] for row in rows if row[1] == k])
            if len(subset):
                emit(f"nmiss{k}", k, f"avg #missing={k}", subset.mean(0), len(subset))

    segments = list(dict.fromkeys(rec["segment"] for rec in records))
    if len(segments) > 1:
        print(f"\n{'segment':>10} {'Dice':>7} {'Sens':>7} {'HD95':>8} {'n':>6}   (AVG15 per cohort block)")
        with open(out_dir / f"{tag}_segments.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["segment", "Dice", "Sens", "HD95", "n_cases"])
            for segment in segments:
                block = [rec for rec in records if rec["segment"] == segment]
                dice, sens, hd = np.array([row[3:6] for row in state_table(block)]).mean(0)
                print(f"{segment:>10} {dice:7.2f} {sens:7.2f} {hd:8.2f} {len(block):6d}")
                writer.writerow([segment, f"{dice:.2f}", f"{sens:.2f}", f"{hd:.2f}", len(block)])
    print(f"[{tag}] results written to {out_dir}")
