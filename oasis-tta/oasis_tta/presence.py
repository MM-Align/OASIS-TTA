"""Region-presence calibrator h (part of Region Refinement).

A frozen logistic model per region predicts, from statistics of the frozen
raw / completed predictions, whether ET / TC / WT is present in the volume.
It is fitted on the source validation split only (simulated missing states)
and stores no image, so it can be deployed source-free.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

KEY_MODALITIES = ((1,), (1, 2), (2, 3))  # ET, TC, WT -> defining sequences
PROB_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)


def _topk_mean(values, fraction=1e-3, minimum=64):
    if values.numel() == 0:
        return 0.0
    k = min(values.numel(), max(minimum, int(values.numel() * fraction)))
    return float(values.topk(k, sorted=False).values.mean().item())


def _mask_dice(a, b):
    denom = int(a.sum().item() + b.sum().item())
    if denom == 0:
        return 1.0
    return float((2 * (a & b).sum().float() / denom).item())


@torch.no_grad()
def extract_features(p_cmp, p_raw, p_ref, state, brain):
    """[3,F] features per region from the three frozen probability maps and the
    availability vector: peak, top-k mean, foreground fractions, mutual agreement."""
    probs = [p_cmp, p_raw, p_ref]
    valid = brain.bool()
    n_brain = max(1, int(valid.sum().item()))
    state = state.detach().float().cpu().numpy().reshape(4)
    rows = []
    for r in range(3):
        obs = float(np.mean([state[k] for k in KEY_MODALITIES[r]]))
        feat = list(state) + [float(4 - state.sum()) / 3.0, obs]
        for prob in probs:
            values = prob[r][valid]
            feat += [float(values.max().item()) if values.numel() else 0.0,
                     _topk_mean(values)]
            feat += [float((values > thr).sum().item()) / n_brain for thr in PROB_THRESHOLDS]
        for thr in (0.2, 0.3, 0.4):
            masks = [(p[r] > thr) & valid for p in probs]
            feat += [_mask_dice(masks[0], masks[1]),
                     _mask_dice(masks[0], masks[2]),
                     _mask_dice(masks[1], masks[2])]
        rows.append(feat)
    return np.asarray(rows, dtype=np.float32)


class PresenceCalibrator:
    def __init__(self, path):
        data = np.load(path)
        self.mean = data["mean"].astype(np.float32)
        self.std = data["std"].astype(np.float32)
        self.weight = data["weight"].astype(np.float32)
        self.bias = data["bias"].astype(np.float32)
        self.threshold = data["threshold"].astype(np.float32)

    def predict(self, features):
        """Presence probability of ET, TC, WT."""
        x = (features - self.mean) / self.std
        logits = (x * self.weight).sum(axis=1) + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


@torch.no_grad()
def presence_rescue(pred, probabilities, scores, score_thresholds, brain,
                    low_threshold=0.1, min_voxels=8):
    """Recover regions that are empty in `pred` but calibrated as present.

    The recovered mask is the highest-evidence connected component of the
    frozen probability maps. Non-empty regions are never changed.
    """
    out = pred.clone().bool()
    was_nonempty = out.flatten(1).any(1)
    rescued = 0
    valid = brain.bool()
    for region in range(3):
        if out[region].any() or scores[region] < score_thresholds[region]:
            continue
        evidence = torch.stack([p[region] for p in probabilities], dim=0).max(dim=0).values
        evidence_np = evidence.cpu().numpy()
        candidate = ((evidence >= low_threshold) & valid).cpu().numpy()
        if int(candidate.sum()) < min_voxels:
            # Very low confidence: take a compact seed around the probability peak.
            valid_np = valid.cpu().numpy()
            peak = np.unravel_index(
                np.where(valid_np, evidence_np, -np.inf).argmax(), evidence_np.shape)
            box = tuple(slice(max(0, p - 3), min(size, p + 4))
                        for p, size in zip(peak, evidence_np.shape))
            local = np.where(valid_np[box], evidence_np[box], -np.inf).reshape(-1)
            finite = np.flatnonzero(np.isfinite(local))
            if finite.size == 0:
                continue
            k = min(min_voxels, finite.size)
            seed = np.zeros(local.shape, dtype=bool)
            seed[finite[np.argpartition(local[finite], -k)[-k:]]] = True
            candidate = np.zeros(evidence_np.shape, dtype=bool)
            candidate[box] = seed.reshape(evidence_np[box].shape)
        labels, count = ndimage.label(candidate)
        best_label, best_score = 0, -np.inf
        for component in range(1, count + 1):
            component_mask = labels == component
            score = float(evidence_np[component_mask].mean()) * np.log1p(int(component_mask.sum()))
            if score > best_score:
                best_label, best_score = component, score
        if best_label == 0:
            continue
        component = ndimage.binary_fill_holes(labels == best_label)
        out[region] = torch.from_numpy(component).to(out.device)
        rescued += 1
    # Keep ET <= TC <= WT. A non-empty parent is preserved exactly and clips a
    # rescued child; only a parent that was empty may inherit a rescued child.
    if was_nonempty[1]:
        out[0] &= out[1]
    else:
        out[1] |= out[0]
    if was_nonempty[2]:
        out[1] &= out[2]
        out[0] &= out[2]
    else:
        out[2] |= out[1]
    return out.float(), rescued


def _fit_region(x, y, seed, epochs):
    """Class-balanced logistic regression for one region."""
    mean = x.mean(0)
    std = x.std(0).clip(1e-6)
    z = (x - mean) / std
    if y.min() == y.max():  # region always present or always absent
        weight = np.zeros(x.shape[1], dtype=np.float32)
        return mean, std, weight, np.float32(20.0 if y[0] > 0 else -20.0), np.float32(0.5)

    torch.manual_seed(seed)
    xt = torch.from_numpy(z).float()
    yt = torch.from_numpy(y).float().view(-1, 1)
    model = nn.Linear(x.shape[1], 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
    n_pos = max(1.0, float(y.sum()))
    n_neg = max(1.0, float(len(y) - y.sum()))
    sample_weight = torch.where(yt > 0.5,
                                torch.full_like(yt, 0.5 * len(y) / n_pos),
                                torch.full_like(yt, 0.5 * len(y) / n_neg))
    for _ in range(epochs):
        loss = (nn.functional.binary_cross_entropy_with_logits(
            model(xt), yt, reduction="none") * sample_weight).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        prob = torch.sigmoid(model(xt)).squeeze(1).numpy()
    # Decision threshold: at most 5% false presence on absent regions, with
    # the highest recall on present regions.
    feasible = []
    for threshold in np.linspace(0.05, 0.95, 181):
        false_presence = np.mean(prob[y == 0] >= threshold)
        recall = np.mean(prob[y == 1] >= threshold)
        if false_presence <= 0.05:
            feasible.append((recall, -threshold, threshold))
    threshold = max(feasible)[2] if feasible else 0.5
    return (mean.astype(np.float32), std.astype(np.float32),
            model.weight.detach().numpy()[0].astype(np.float32),
            np.float32(model.bias.detach().item()), np.float32(threshold))


def fit_calibrator(features, labels, seed=1337, epochs=1000):
    """features [N,3,F], labels [N,3] (region present) -> calibrator arrays."""
    fits = [_fit_region(features[:, r], labels[:, r], seed + r, epochs) for r in range(3)]
    mean, std, weight, bias, threshold = zip(*fits)
    return dict(mean=np.stack(mean), std=np.stack(std), weight=np.stack(weight),
                bias=np.asarray(bias), threshold=np.asarray(threshold))
