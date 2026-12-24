"""OASIS-TTA: continual test-time adaptation for multi-sequence brain-tumour MRI
segmentation with missing sequences (MM-CTTA)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUBJECT_LISTS = REPO / "protocol" / "subjects"
MANIFESTS = REPO / "data" / "manifests"
CHECKPOINTS = REPO / "checkpoints"
RESULTS = REPO / "results"
