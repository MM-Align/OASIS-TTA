"""Building blocks shared by OASIS-TTA and the baselines."""
import math

import numpy as np
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference

MAX_ENTROPY = 3 * math.log(2.0)  # three independent sigmoid outputs


def sliding_window(fn, image, roi, overlap, sw_batch_size):
    """Full-volume output [C,H,W,D] of `fn` by Gaussian-weighted sliding windows."""
    return sliding_window_inference(image.unsqueeze(0), roi, sw_batch_size, fn,
                                    overlap=overlap, mode="gaussian")[0]


def configure_bn_affine(model, extra_affine=()):
    """Train only the normalisation affine parameters; BatchNorm uses batch statistics.

    `extra_affine` lists replacement normalisation layers whose weight / bias
    are trainable as well. Returns the trainable parameters.
    """
    model.train()
    params = []
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        elif not isinstance(m, extra_affine):
            continue
        m.weight.requires_grad_(True)
        m.bias.requires_grad_(True)
        params += [m.weight, m.bias]
    keep = {id(p) for p in params}
    for p in model.parameters():
        if id(p) not in keep:
            p.requires_grad_(False)
    return params


def ema_update(teacher, student, momentum):
    with torch.no_grad():
        for pt, ps in zip(teacher.parameters(), student.parameters()):
            pt.mul_(momentum).add_(ps * (1 - momentum))


def entropy_map(logits):
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    return -(p * torch.log(p) + (1 - p) * torch.log(1 - p))


def brain_entropy(logits, x):
    """Entropy summed over regions, averaged over brain voxels (non-zero input)."""
    h = entropy_map(logits).sum(1)
    brain = (x.abs().sum(1) > 0).float()
    return (h * brain).sum() / brain.sum().clamp(min=1.0)


def tv3d(p):
    """Total variation of a probability map [B,C,H,W,D] (smoothness / connectivity)."""
    dz = (p[:, :, 1:] - p[:, :, :-1]).abs().mean()
    dy = (p[:, :, :, 1:] - p[:, :, :, :-1]).abs().mean()
    dx = (p[:, :, :, :, 1:] - p[:, :, :, :, :-1]).abs().mean()
    return dz + dy + dx


def compactness3d(p, eps=1e-6):
    """Surface-to-volume ratio of a probability map (integrity)."""
    volume = p.sum(dim=[2, 3, 4]) + eps
    surface = tv3d(p) * p.shape[2] * p.shape[3] * p.shape[4]
    return (surface / volume).mean()


def random_brain_patch(image, size, rng):
    """Crop [C,H,W,D] (numpy) to `size`, centred on a random brain voxel."""
    _, H, W, D = image.shape
    ph, pw, pd = [min(s, d) for s, d in zip(size, (H, W, D))]
    brain = np.argwhere(np.abs(image).sum(0) > 0)
    if len(brain):
        c = brain[rng.randint(len(brain))]
        h0 = int(np.clip(c[0] - ph // 2, 0, H - ph))
        w0 = int(np.clip(c[1] - pw // 2, 0, W - pw))
        d0 = int(np.clip(c[2] - pd // 2, 0, D - pd))
    else:
        h0, w0, d0 = rng.randint(H - ph + 1), rng.randint(W - pw + 1), rng.randint(D - pd + 1)
    return image[:, h0:h0 + ph, w0:w0 + pw, d0:d0 + pd]
