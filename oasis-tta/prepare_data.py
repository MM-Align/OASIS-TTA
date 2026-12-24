#!/usr/bin/env python
"""Locate the BraTS cases on disk and write one manifest per subject list.

    python prepare_data.py --gli DIR --ssa DIR --ped DIR --mets DIR

Each DIR is searched recursively for case folders named like their case
(BraTS-GLI-00000-000/, ...) holding <case>-{t1n,t1c,t2w,t2f,seg}.nii.gz.
The cases and their order are fixed by protocol/subjects/*.txt; a cohort
whose directory is not given is skipped. Output: data/manifests/<list>.csv
with the columns subject_id, cohort, t1, t1gd, t2, flair, seg.
"""
import argparse
import csv
from pathlib import Path

from oasis_tta import MANIFESTS, SUBJECT_LISTS
from oasis_tta.data import MANIFEST_FIELDS

SUFFIX = {"t1": "t1n", "t1gd": "t1c", "t2": "t2w", "flair": "t2f", "seg": "seg"}
LISTS = {"gli": ("gli_train", "gli_val", "gli_idtest"),
         "ssa": ("ssa",), "ped": ("ped",), "mets": ("mets",)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gli", help="BraTS 2023 adult glioma training data (source)")
    ap.add_argument("--ssa", help="BraTS 2023 Sub-Saharan Africa training data")
    ap.add_argument("--ped", help="BraTS 2023 paediatric training data")
    ap.add_argument("--mets", help="Pretreat-MetsToBrain-Masks (brain metastases)")
    ap.add_argument("--out", default=MANIFESTS)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cohort, lists in LISTS.items():
        root = getattr(args, cohort)
        if not root:
            continue
        folders = {p.parent.name: p.parent
                   for p in Path(root).expanduser().resolve().rglob("*-t1n.nii.gz")}
        for name in lists:
            subjects = (SUBJECT_LISTS / f"{name}.txt").read_text().split()
            rows, missing = [], []
            for subject in subjects:
                files = {key: folders.get(subject, Path()) / f"{subject}-{suffix}.nii.gz"
                         for key, suffix in SUFFIX.items()}
                if all(path.is_file() for path in files.values()):
                    rows.append({"subject_id": subject, "cohort": cohort,
                                 **{key: str(path) for key, path in files.items()}})
                else:
                    missing.append(subject)
            if missing:
                raise SystemExit(f"[{name}] {len(missing)} of {len(subjects)} cases are "
                                 f"incomplete or not found under {root}, e.g. {missing[:3]}")
            with open(out / f"{name}.csv", "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            print(f"{name:>10}: {len(rows):4d} cases -> {out / (name + '.csv')}")


if __name__ == "__main__":
    main()
