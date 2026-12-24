"""VISTA baseline on the continual stream.

Student with trainable BatchNorm affine parameters and an EMA Teacher. Each
step builds two intervention views of the patch,
  LFCCS : swap of the low-frequency amplitude between two random sequences,
  UGPS  : swap of two random sequences inside uncertain regions,
and uses the variance of the Teacher over the three views to gate a
hierarchy-fixed pseudo-label loss and an interventional consistency loss.
The Teacher predicts.
"""
import copy

import torch
import torch.nn.functional as F

from ..common import configure_bn_affine, ema_update
from ..method import PatchTTA


def sigmoid_entropy(p, eps=1e-8):
    entropy = -(p * torch.log(p.clamp_min(eps)) + (1.0 - p) * torch.log((1.0 - p).clamp_min(eps)))
    return entropy.mean(dim=1, keepdim=True)


@torch.no_grad()
def swap_lowfreq_amplitude(x, ratio, pair, eps=1e-8):
    """Exchange the centred low-frequency amplitude block of two channels."""
    a, b = pair
    D, H, W = x.shape[2:]
    spectrum = torch.fft.fftshift(torch.fft.fftn(x.to(torch.float32), dim=(-3, -2, -1)),
                                  dim=(-3, -2, -1))
    amplitude = spectrum.abs()
    phase = spectrum / amplitude.clamp_min(eps)
    sizes = [max(1, round(n * min(float(ratio), 0.5))) for n in (D, H, W)]
    (z0, z1), (y0, y1), (x0, x1) = [
        (max(0, n // 2 - s // 2), max(0, n // 2 - s // 2) + s) for n, s in zip((D, H, W), sizes)]
    swapped = amplitude.clone()
    swapped[:, a, z0:z1, y0:y1, x0:x1] = amplitude[:, b, z0:z1, y0:y1, x0:x1]
    swapped[:, b, z0:z1, y0:y1, x0:x1] = amplitude[:, a, z0:z1, y0:y1, x0:x1]
    out = torch.fft.ifftn(torch.fft.ifftshift(swapped * phase, dim=(-3, -2, -1)), dim=(-3, -2, -1))
    return out.real.to(x.dtype)


@torch.no_grad()
def swap_uncertain_patches(x, uncertainty, quantile, dilate, pair):
    """Exchange two channels inside the (dilated) most uncertain voxels."""
    a, b = pair
    threshold = torch.quantile(uncertainty.view(x.shape[0], -1), float(quantile), dim=1)
    mask = uncertainty >= threshold.view(-1, 1, 1, 1, 1)
    if dilate > 1:
        dilate += 1 - dilate % 2  # odd kernel
        mask = F.max_pool3d(mask.float(), kernel_size=dilate, stride=1, padding=dilate // 2) > 0
    if not mask.any():
        return x
    out = x.clone()
    m = mask[:, 0]
    xa, xb = out[:, a].clone(), out[:, b].clone()
    out[:, a] = torch.where(m, xb, out[:, a])
    out[:, b] = torch.where(m, xa, out[:, b])
    return out


def gated_pseudo_label_loss(logits, teacher_prob, variance, pos_thr, neg_thr, var_thr, neg_weight):
    p = teacher_prob.detach().clone()
    p[:, 1] = torch.maximum(p[:, 1], p[:, 0])  # ET <= TC <= WT
    p[:, 2] = torch.maximum(p[:, 2], p[:, 1])
    agree = variance.detach() <= var_thr
    positive = (p >= pos_thr) & agree
    negative = (p <= neg_thr) & agree
    if not (positive | negative).any():
        return torch.zeros((), device=logits.device)
    target = torch.where(positive, torch.ones_like(p), torch.zeros_like(p))
    weight = torch.where(negative, torch.full_like(target, float(neg_weight)), target)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * weight).sum() / weight.sum().clamp_min(1.0)


class VISTA(PatchTTA):
    HPARAMS = dict(lr=1e-4, steps=10, ema=0.99, lowfreq_ratio=0.10, unc_quantile=0.95,
                   dilate=15, pos_thr=0.95, neg_thr=0.05, var_thr=0.02, neg_weight=0.1,
                   w_pl=1.0, w_cons=1.0)

    def setup(self):
        self.params = configure_bn_affine(self.model)
        self.opt = torch.optim.Adam(self.params, lr=self.hp.lr)
        self.teacher = copy.deepcopy(self.model)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def random_pair(self):
        a = int(self.rng.randint(4))
        b = int(self.rng.randint(4))
        while b == a:
            b = int(self.rng.randint(4))
        return a, b

    def adapt(self, patch):
        hp = self.hp
        thresholds = [torch.tensor(v, device=self.device).view(1, 1, 1, 1, 1)
                      for v in (hp.pos_thr, hp.neg_thr, hp.var_thr)]
        for _ in range(hp.steps):
            with torch.no_grad():
                t_full = torch.sigmoid(self.teacher(patch))
                view_lf = swap_lowfreq_amplitude(patch, hp.lowfreq_ratio, self.random_pair())
                view_ug = swap_uncertain_patches(patch, sigmoid_entropy(t_full), hp.unc_quantile,
                                                 hp.dilate, self.random_pair())
                variance = torch.stack([t_full, torch.sigmoid(self.teacher(view_lf)),
                                        torch.sigmoid(self.teacher(view_ug))]).var(0)
            loss_pl = gated_pseudo_label_loss(self.model(patch), t_full, variance,
                                              *thresholds, hp.neg_weight)
            gate = (variance <= thresholds[2]).float()
            loss_cons = 0.0
            for view in (view_lf, view_ug):
                bce = F.binary_cross_entropy_with_logits(
                    self.model(view), t_full.detach(), reduction="none")
                loss_cons = loss_cons + (bce * gate).sum() / gate.sum().clamp_min(1.0)
            loss = hp.w_pl * loss_pl + hp.w_cons * (loss_cons / 2.0)
            self.update(loss, self.params, self.opt)
            ema_update(self.teacher, self.model, hp.ema)

    def prediction_model(self):
        return self.teacher
