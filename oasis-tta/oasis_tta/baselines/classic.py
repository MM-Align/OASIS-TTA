"""General-purpose TTA baselines, adapted to 3D multi-label (ET / TC / WT) segmentation.

  source : frozen source model (no adaptation)
  tent   : entropy minimisation on BatchNorm affine parameters (Wang et al., 2021)
  eata   : reliable and non-redundant sample selection (Niu et al., 2022), source-free part
  sar    : sharpness-aware reliable entropy minimisation with recovery (Niu et al., 2023)
  cotta  : EMA teacher, augmentation-averaged pseudo-labels, stochastic restore (Wang et al., 2022)
  come   : conservative entropy minimisation (entropy with a marginal-entropy anti-collapse term)
  membn  : memory-queue BatchNorm statistics (Kang et al., 2024) with Tent updates

Entropy is averaged over brain voxels (non-zero input).
"""
import collections
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import MAX_ENTROPY, brain_entropy, configure_bn_affine
from ..method import PatchTTA


class Source(PatchTTA):
    def setup(self):
        self.model.eval()

    def step(self, sample):
        return self.predict(sample["image"].to(self.device))


class Tent(PatchTTA):
    HPARAMS = dict(lr=1e-4)

    def setup(self):
        self.params = configure_bn_affine(self.model)
        self.opt = torch.optim.Adam(self.params, lr=self.hp.lr)

    def adapt(self, patch):
        self.update(brain_entropy(self.model(patch), patch), self.params, self.opt)


class MemBN3d(nn.Module):
    """Normalise with the mean of the last K batch statistics."""

    def __init__(self, bn, K):
        super().__init__()
        self.weight, self.bias, self.eps = bn.weight, bn.bias, bn.eps
        self.queue = collections.deque(maxlen=K)

    def forward(self, x):
        dims = [0, 2, 3, 4]
        self.queue.append((x.mean(dims).detach(), x.var(dims, unbiased=False).detach()))
        mean = torch.stack([q[0] for q in self.queue]).mean(0)
        var = torch.stack([q[1] for q in self.queue]).mean(0)
        xn = (x - mean.view(1, -1, 1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1, 1) + self.eps)
        return xn * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1)


def swap_membn(module, K):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm3d):
            setattr(module, name, MemBN3d(child, K))
        else:
            swap_membn(child, K)


class MemBN(Tent):
    HPARAMS = dict(lr=1e-4, queue=32)

    def setup(self):
        swap_membn(self.model, self.hp.queue)
        self.params = configure_bn_affine(self.model, extra_affine=(MemBN3d,))
        self.opt = torch.optim.Adam(self.params, lr=self.hp.lr)


class COME(Tent):
    HPARAMS = dict(lr=1e-4, marginal_weight=1.0)

    def adapt(self, patch):
        logits = self.model(patch)
        mean_prob = torch.sigmoid(logits).mean(dim=[0, 2, 3, 4]).clamp(1e-6, 1 - 1e-6)
        marginal = -(mean_prob * torch.log(mean_prob)
                     + (1 - mean_prob) * torch.log(1 - mean_prob)).sum()
        loss = brain_entropy(logits, patch) - self.hp.marginal_weight * marginal
        self.update(loss, self.params, self.opt)


class EATA(Tent):
    HPARAMS = dict(lr=1e-4, e_margin=0.4, d_margin=0.05)

    def setup(self):
        super().setup()
        self.e_margin = self.hp.e_margin * MAX_ENTROPY
        self.mean_prob = None  # moving average of the mean prediction

    def adapt(self, patch):
        logits = self.model(patch)
        entropy = brain_entropy(logits, patch)
        if entropy.item() >= self.e_margin:  # unreliable
            return
        current = torch.sigmoid(logits).mean(dim=[0, 2, 3, 4]).detach()
        redundant = (self.mean_prob is not None and F.cosine_similarity(
            current, self.mean_prob, dim=0).item() > 1 - self.hp.d_margin)
        self.mean_prob = (current if self.mean_prob is None
                          else 0.9 * self.mean_prob + 0.1 * current)
        if redundant:
            return
        weight = torch.exp((torch.tensor(self.e_margin, device=self.device) - entropy).detach())
        self.update(weight * entropy, self.params, self.opt)


class SAR(PatchTTA):
    HPARAMS = dict(lr=1e-4, e_margin=0.4, rho=0.05, reset_thr=0.02)

    def setup(self):
        self.params = configure_bn_affine(self.model)
        self.opt = torch.optim.SGD(self.params, lr=self.hp.lr, momentum=0.9)
        self.initial_state = copy.deepcopy(self.model.state_dict())
        self.e_margin = self.hp.e_margin * MAX_ENTROPY
        self.ema_loss = None

    def _perturb(self, steps, sign):
        with torch.no_grad():
            for p, step in zip([p for p in self.params if p.grad is not None], steps):
                p.add_(sign * step)

    def adapt(self, patch):
        params, opt = self.params, self.opt
        entropy = brain_entropy(self.model(patch), patch)
        if entropy.item() >= self.e_margin:
            return
        opt.zero_grad(set_to_none=True)
        entropy.backward()
        grad_norm = torch.norm(torch.stack(
            [p.grad.norm() for p in params if p.grad is not None])) + 1e-12
        steps = [self.hp.rho * p.grad / grad_norm for p in params if p.grad is not None]
        self._perturb(steps, 1.0)  # ascend to the sharpest nearby point
        entropy = brain_entropy(self.model(patch), patch)
        opt.zero_grad(set_to_none=True)
        entropy.backward()
        self._perturb(steps, -1.0)
        if entropy.item() < self.e_margin:
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            value = entropy.item()
            self.ema_loss = value if self.ema_loss is None else 0.9 * self.ema_loss + 0.1 * value
            if self.ema_loss < self.hp.reset_thr:  # collapse: recover the source model
                self.model.load_state_dict(self.initial_state)
                self.ema_loss = None
        opt.zero_grad(set_to_none=True)


class CoTTA(PatchTTA):
    HPARAMS = dict(lr=1e-4, ema=0.999, restore=0.01)

    def setup(self):
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.model.train()
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.hp.lr)
        self.teacher = copy.deepcopy(self.model)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.source_state = copy.deepcopy(self.model.state_dict())

    def adapt(self, patch):
        with torch.no_grad():
            probs = [torch.sigmoid(self.teacher(patch))]
            for axis in (2, 3, 4):
                probs.append(torch.flip(
                    torch.sigmoid(self.teacher(torch.flip(patch, [axis]))), [axis]))
            pseudo = torch.stack(probs).mean(0).clamp(1e-6, 1 - 1e-6)
        loss = F.binary_cross_entropy_with_logits(self.model(patch), pseudo)
        self.update(loss, self.model.parameters(), self.opt)
        with torch.no_grad():
            for pt, ps in zip(self.teacher.parameters(), self.model.parameters()):
                pt.mul_(self.hp.ema).add_(ps * (1 - self.hp.ema))
            if self.hp.restore > 0:
                for name, p in self.model.named_parameters():
                    restore = torch.rand_like(p) < self.hp.restore
                    p.data = torch.where(restore, self.source_state[name].to(self.device), p.data)

    def prediction_model(self):
        return self.teacher
