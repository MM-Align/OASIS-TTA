"""BraTS volumes, preprocessing, and the continual missing-modality stream."""
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .states import all_states, n_missing, state_to_code

MODALITY_KEYS = ("t1", "t1gd", "t2", "flair")  # channel order T1, T1Gd, T2, FLAIR
REGIONS = ("ET", "TC", "WT")
# BraTS 2023 labels: 1 = necrotic core, 2 = oedema, 3 = enhancing tumour.
REGION_LABELS = {"ET": (3,), "TC": (1, 3), "WT": (1, 2, 3)}
MANIFEST_FIELDS = ("subject_id", "cohort", *MODALITY_KEYS, "seg")

# Named streams: a stream is a sequence of cohort blocks, each block being the
# full 15-state pass over one cohort. The model is never reset inside a stream.
STREAMS = {
    "ssa": ("ssa",),
    "ped": ("ped",),
    "mets": ("mets",),
    "cross": ("ssa", "ped", "mets", "ssa"),      # cross-cohort stream with an SSA revisit
    "cross_x3": ("ssa", "ped", "mets") * 3,      # three rounds over the three cohorts
}


def read_manifest(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def load_volume(path):
    return np.asanyarray(nib.load(path).dataobj).astype(np.float32)


def _otsu(values):
    hist, edges = np.histogram(values, bins=256)
    p = hist / max(hist.sum(), 1)
    w = np.cumsum(p)
    centers = (edges[:-1] + edges[1:]) / 2
    mu = np.cumsum(p * centers)
    sigma = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    i = int(np.nanargmax(sigma))
    return (edges[i] + edges[i + 1]) / 2


def preprocess(image, state):
    """Zero-fill the missing sequences and z-score the available ones.

    The brain mask is the Otsu foreground of the mean over the available
    sequences. For skull-stripped volumes (exact-zero background) this equals
    the non-zero mask, so the normalisation matches source training.
    image: [4,H,W,D] raw intensities; state: four values in {0,1}.
    """
    available = [c for c in range(4) if state[c] > 0]
    out = np.zeros_like(image)
    mean = image[available].mean(0)
    brain = mean > _otsu(mean.ravel())
    if brain.sum() < 1000:  # degenerate threshold
        brain = mean > 0
    for c in available:
        values = image[c][brain]
        if values.size:
            out[c] = (image[c] - values.mean()) / (values.std() + 1e-8)
            out[c][~brain] = 0.0
        else:
            out[c] = image[c]
    return out


def seg_to_regions(seg):
    """Label map [H,W,D] -> nested region masks [3,H,W,D] in ET, TC, WT order."""
    return np.stack([np.isin(seg, REGION_LABELS[r]) for r in REGIONS]).astype(np.float32)


def load_case(row, state, with_label=True):
    image = np.stack([load_volume(row[m]) for m in MODALITY_KEYS], axis=0)
    sample = {
        "image": torch.from_numpy(preprocess(image, state)).float(),
        "mask": torch.tensor(state, dtype=torch.float32),  # availability vector
        "subject_id": row["subject_id"],
        "cohort": row["cohort"],
    }
    if with_label:
        sample["label"] = torch.from_numpy(seg_to_regions(load_volume(row["seg"]))).float()
    return sample


class SourceDataset(Dataset):
    """Complete-input (state 1111) cases of one manifest, for source training."""

    def __init__(self, manifest, with_label=True):
        self.rows = read_manifest(manifest)
        self.with_label = with_label

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return load_case(self.rows[index], (1, 1, 1, 1), self.with_label)


def parse_stream(name):
    """A named stream, or cohort blocks joined by '+', e.g. 'ped+ssa'."""
    return STREAMS.get(name) or tuple(name.split("+"))


class StreamDataset(Dataset):
    """Continual 15-state stream.

    Each cohort block is state-major: every case is presented once under
    state 1111, then once under each one-missing state, each two-missing
    state and finally each single-sequence state. Blocks follow each other
    without any boundary signal. One item is one online step.
    """

    def __init__(self, stream, manifest_dir):
        self.plan = []  # (manifest row, state, segment)
        for index, cohort in enumerate(parse_stream(stream)):
            rows = read_manifest(Path(manifest_dir) / f"{cohort}.csv")
            segment = f"{index + 1}-{cohort}"
            for state in all_states():
                self.plan += [(row, state, segment) for row in rows]

    def __len__(self):
        return len(self.plan)

    def __getitem__(self, step):
        row, state, segment = self.plan[step]
        sample = load_case(row, state)
        sample.update(step=step, segment=segment,
                      state_code=state_to_code(state), n_missing=n_missing(state))
        return sample
