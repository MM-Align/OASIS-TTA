# OASIS-TTA

Continual test-time adaptation for multi-sequence brain-tumour MRI segmentation
when MRI sequences are missing. This repository contains the benchmark
setting (MM-CTTA), the data protocol, OASIS-TTA, and 19 baselines that run
through the same stream, model and metric code.

## Setting: missing-modality continual test-time adaptation (MM-CTTA)

A segmenter is trained once on complete four-sequence adult glioma scans
(T1, T1Gd, T2, FLAIR) and then deployed on other cohorts, where any subset of
the sequences may be missing.

- **Source-free.** After source training, no source image is kept or replayed.
- **Online, batch size 1.** Each target volume is seen once, unlabelled.
- **Continual.** The model state persists over the whole stream. Nothing is
  reset between availability states or between cohorts, and cohort
  boundaries are not announced.
- **Known availability.** A missing sequence is zero-filled and the 4-bit
  availability vector is given to the method. Four sequences give 15
  non-empty availability states (`1111` = complete, `1110` = FLAIR missing,
  `0100` = T1Gd only; bit order T1, T1Gd, T2, FLAIR).
- **Labels are used only to score a prediction after it has been made.**

**Stream.** One cohort block is state-major and goes from easy to hard: every
case under `1111`, then every case under each of the four one-missing
states, the six two-missing states and the four single-sequence states.

| `--stream` | Blocks | Steps |
|---|---|---|
| `ssa` | SSA | 60 x 15 = 900 |
| `ped` | PED | 99 x 15 = 1,485 |
| `mets` | Mets | 200 x 15 = 3,000 |
| `cross` | SSA -> PED -> Mets -> SSA | 6,285 |
| `cross_x3` | (SSA -> PED -> Mets) x 3 | 16,155 |

Any other sequence of blocks can be written with `+`, for example
`--stream ped+ssa` or `--stream gli_idtest` (in-distribution reference).

**Metrics.** Dice, sensitivity and HD95 of the nested regions ET, TC and WT.
HD95 is 0 mm when prediction and label are both empty and 373.13 mm when
exactly one of them is empty; every case counts. `AVG15` is the mean over
the 15 states of the per-state means, macro-averaged over the three regions.

## Method

For every test volume `x` with availability vector `m`:

1. **CMIR** (cross-modal information recovery). A frozen completion network
   `G` fills the missing sequences: `x_hat = m * x + (1 - m) * G([x, m])`.
2. **OSSA** (observability-aware safe structural adaptation). One update of
   the Student's BatchNorm affine parameters on a patch of `x_hat`. Hard
   pseudo-labels of an EMA Teacher are weighted per region by the
   observability `o_r`, the available fraction of the sequences that define
   the region (ET: T1Gd; TC: T1Gd, T2; WT: T2, FLAIR). A structural prior
   (total variation + compactness) is added.
3. **HREF** (two-level region-evidence fusion) and **Region Refinement**.
   `p_ref = RF(Anchor(x_hat), Anchor(x))` is a frozen reference;
   `p = RF(Student(x_hat), p_ref)` lets the adapted Student override it only
   in regions where its foreground evidence is stronger. Refinement then
   enforces ET <= TC <= WT, applies state-dependent thresholds, rescues
   regions left empty by the fusion, applies a calibrated presence rescue,
   and places an ET seed inside TC when T1Gd is missing (NRPP).

The Anchor (source segmenter), `G` and the presence calibrator are obtained
on source data only and stay frozen at test time.

| Component | Code |
|---|---|
| CMIR | `oasis_tta/oasis.py: complete`, training in `train_cmir.py` |
| OSSA | `oasis_tta/oasis.py: observability, ossa_loss, OASIS.adapt` |
| HREF | `oasis_tta/oasis.py: region_evidence, region_fuse` |
| Region Refinement | `oasis_tta/oasis.py: enforce_hierarchy, binarize_with_empty_rescue, nrpp`; `oasis_tta/presence.py` |
| Online loop | `oasis_tta/oasis.py: OASIS.step` |

## Repository layout

```
oasis_tta/
  states.py        15 availability states
  data.py          preprocessing, label regions, stream definitions and dataset
  models.py        segmenter and CMIR network
  method.py        interface shared by all methods
  common.py        shared losses and utilities
  metrics.py       Dice / sensitivity / HD95 and result tables
  oasis.py         OASIS-TTA
  presence.py      region-presence calibrator
  baselines/       classic.py, medical.py, vista.py, extra.py
protocol/subjects/ case lists that fix the splits and the stream order
prepare_data.py    write the data manifests
train_source.py    source segmenter
train_cmir.py      CMIR completion network
calibrate_presence.py   presence calibrator
run_tta.py         run one method on one stream
run_benchmark.sh   run many methods and streams over several GPUs
```

## Installation

```bash
pip install -r requirements.txt
```

## Data

All cohorts are BraTS-style: skull-stripped, co-registered, 240 x 240 x 155,
with labels 1 = necrotic core, 2 = oedema, 3 = enhancing tumour.
ET = {3}, TC = {1, 3}, WT = {1, 2, 3}.

| Cohort | Role | Dataset | Cases | Obtained from |
|---|---|---|---|---|
| GLI | source | BraTS 2023 Adult Glioma, training set (`ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData`) | 1,251 | BraTS 2023 challenge; Hugging Face mirror `Chengming2/brain1` |
| SSA | target | BraTS 2023 Sub-Saharan Africa, training set V2 (`ASNR-MICCAI-BraTS2023-SSA-Challenge-TrainingData_V2`) | 60 | BraTS 2023 challenge; Hugging Face mirror `Angelou0516/brats2023-ssa` |
| PED | target | BraTS 2023 Paediatric, training set (`ASNR-MICCAI-BraTS2023-PED-Challenge-TrainingData`) | 99 | BraTS 2023 challenge; Hugging Face mirror `Angelou0516/brats2023-ped-dataset` |
| Mets | target | Brain metastases, `Pretreat-MetsToBrain-Masks` (cases named `BraTS-MET-*`), labelled cases | 200 | The Cancer Imaging Archive; Hugging Face mirror `Chengming2/brain1` |

- The target cohorts cover shifts in scanner and field strength (SSA),
  population (PED) and pathology (Mets).
- GLI is split once at random (seed 1337) into 1,001 training, 125
  validation and 125 in-distribution test cases. All hyper-parameters, the
  missing-state thresholds and the presence calibrator are set on the source
  validation split.
- The PED protocol uses the BraTS 2023 release with labels {1, 2, 3}.
  The BraTS 2024 paediatric release uses a different four-label scheme.
- `protocol/subjects/*.txt` lists the cases of every split in stream order.

Download the four datasets, then write the manifests:

```bash
python prepare_data.py --gli /path/to/GLI --ssa /path/to/SSA --ped /path/to/PED --mets /path/to/Mets
```

Each directory is searched recursively for case folders
`<case>/<case>-{t1n,t1c,t2w,t2f,seg}.nii.gz`. The manifests are written to
`data/manifests/`; the script stops if a listed case is missing.

Preprocessing (`oasis_tta/data.py: preprocess`) zero-fills the missing
sequences and z-scores each available sequence inside the brain mask.

## Frozen components (source data only)

```bash
python train_source.py          # -> checkpoints/source/best.pth
python train_cmir.py            # -> checkpoints/cmir/best.pth
python calibrate_presence.py    # -> checkpoints/presence/calibrator.npz
```

- Source segmenter: MONAI 3D U-Net (channels 32/64/128/256/512), complete
  inputs only, Dice + BCE, 128^3 patches, batch 2, SGD 0.01 with polynomial
  decay, 25k iterations.
- CMIR network `G`: 3D U-Net (channels 16/32/64/128), 8 input channels
  (zero-filled volume + availability mask), self-supervised with one to
  three randomly hidden sequences, weighted L1, Adam 2e-4, 20k iterations.
- Presence calibrator: one class-balanced logistic model per region on
  statistics of the frozen predictions, fitted on the simulated 15-state
  stream of the source validation split.

## Running

```bash
# OASIS-TTA on the three cohort streams and on the cross-cohort streams
python run_tta.py --method oasis --stream ssa
python run_tta.py --method oasis --stream ped
python run_tta.py --method oasis --stream mets
python run_tta.py --method oasis --stream cross
python run_tta.py --method oasis --stream cross_x3

# a baseline
python run_tta.py --method tent --stream ssa --device cuda:1

# everything, one job per GPU at a time
GPUS="0 1 2 3" bash run_benchmark.sh
GPUS="0 1" METHODS="oasis source tent cotta smart rotta" STREAMS="cross cross_x3" bash run_benchmark.sh
```

Every method uses the same source checkpoint, 128^3 adaptation patch,
128^3 sliding window (overlap 0.5), seed 1337 and binarisation threshold
0.5. Hyper-parameters of a method are the `HPARAMS` of its class and can be
overridden on the command line, e.g. `--set lr=5e-5 ema=0.995`.
`--limit N` runs only the first N steps, `--no_hd95` skips HD95.

Outputs in `results/`:

- `<method>_<stream>_percase.csv`: one row per step with Dice, sensitivity
  and HD95 of ET, TC and WT;
- `<method>_<stream>_table.csv`: the 15 states, `AVG15`, and the averages by
  number of missing sequences;
- `<method>_<stream>_segments.csv` (multi-block streams): `AVG15` per cohort
  block, e.g. the first SSA visit against the revisit.

### OASIS-TTA hyper-parameters

| Name | Value | Meaning |
|---|---|---|
| `lr` | 1e-4 | Adam on the Student's BatchNorm affine parameters, one step per volume, gradient clipping 1.0 |
| `ema` | 0.99 | Teacher momentum |
| `pos_thr` | 0.9 | hard pseudo-label threshold |
| `w_struct` | 0.1 | weight of the structural prior (total variation + `w_integ` x compactness) |
| `w_integ` | 0.1 | weight of compactness inside the structural prior |
| `fuse_k` | 10 | sharpness of the regional evidence gate |
| `--thr`, `missing_thr` | 0.5; 0.3 / 0.4 / 0.4 | ET / TC / WT thresholds for complete and incomplete inputs |
| `rescue_peak`, `rescue_min_voxels` | 0.65, 8 | empty-region rescue |
| `presence_min_score`, `presence_low_thr`, `presence_min_voxels` | 0.5, 0.1, 8 | calibrated presence rescue |
| `nrpp_radius`, `nrpp_min_tc` | 2, 27 | ET seed inside TC when T1Gd is missing |

## Baselines

The baselines are re-implemented for 3D multi-label (ET / TC / WT)
segmentation at batch size 1. Each starts from the same source segmenter
and follows the source-free, online, continual protocol.

| `--method` | Method | Updated at test time | File |
|---|---|---|---|
| `source` | frozen source model | nothing | `classic.py` |
| `tent` | Tent (Wang et al., 2021) | BatchNorm affine | `classic.py` |
| `eata` | EATA, source-free part (Niu et al., 2022) | BatchNorm affine | `classic.py` |
| `sar` | SAR (Niu et al., 2023) | BatchNorm affine | `classic.py` |
| `cotta` | CoTTA (Wang et al., 2022) | all weights | `classic.py` |
| `come` | conservative entropy minimisation | BatchNorm affine | `classic.py` |
| `membn` | MemBN (Kang et al., 2024) | BatchNorm statistics and affine | `classic.py` |
| `rotta` | RoTTA | robust BatchNorm | `extra.py` |
| `deyo` | DeYO | BatchNorm affine | `extra.py` |
| `smart` | SmaRT | BatchNorm affine | `medical.py` |
| `vptta` | VPTTA (CVPR 2024) | input prompt | `medical.py` |
| `pass` | PASS (TMI 2024) | input adaptor | `medical.py` |
| `testfit` | TestFit (MedIA 2024) | all weights | `medical.py` |
| `ttga` | TTGA (MedIA 2026), generator-free approximation | nothing | `medical.py` |
| `vista` | VISTA | BatchNorm affine | `vista.py` |
| `tegda` | TEGDA | all weights except the output layer | `extra.py` |
| `sictta` | SicTTA | nothing (feature memory) | `extra.py` |
| `grata` | GraTa | BatchNorm affine | `extra.py` |
| `drtta` | DR-TTA | robust BatchNorm | `extra.py` |

## Runtime

- cuDNN is disabled by default; `--cudnn` enables it.
- One step of OASIS-TTA runs the completion network once and the segmenter
  three times over the volume (Anchor on raw and completed input, Student on
  completed input) plus one Student update on a patch.
