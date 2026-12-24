"""Medical-image TTA baselines, ported to the 3D multi-label patch / sliding-window pipeline.

  smart   : SmaRT. Dual EMA teachers, style augmentation, pseudo-labels and
            structural priors (consistency, integrity, connectivity); updates
            the BatchNorm affine parameters.
  vptta   : VPTTA (CVPR 2024). Low-frequency input prompt, warm-up AdaBN and a
            memory bank of prompts; only the prompt is optimised.
  pass    : PASS (TMI 2024). Input data adaptor as a style prompt, with entropy
            minimisation and flip consistency; only the adaptor is trained. The
            cross-attention prompt of the original is specific to its 2D
            architecture and is not ported.
  testfit : TestFit (MedIA 2024). A degraded view through the trainable network
            and the original view through a frozen copy are blended; the
            high-entropy blend gives thresholded pseudo-labels.
  ttga    : TTGA (MedIA 2026), generator-free approximation: the diffusion
            generator is replaced by flips and intensity jitter, and the
            predictions of all views are averaged.
"""
import collections
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import brain_entropy, compactness3d, configure_bn_affine, ema_update, entropy_map, tv3d
from ..method import PatchTTA


class SmaRT(PatchTTA):
    HPARAMS = dict(lr=1e-3, w_struct=0.1, w_integ=0.1, ema_slow=0.99, ema_fast=0.95)

    def setup(self):
        self.params = configure_bn_affine(self.model)
        self.opt = torch.optim.AdamW(self.params, lr=self.hp.lr)
        self.teachers = [copy.deepcopy(self.model), copy.deepcopy(self.model)]  # slow, fast
        for teacher in self.teachers:
            for p in teacher.parameters():
                p.requires_grad_(False)

    def style_augment(self, x):
        """Composite contrast / brightness / noise perturbation of a z-scored patch."""
        contrast = 0.7 + 0.6 * float(self.rng.rand())
        brightness = (float(self.rng.rand()) - 0.5) * 0.2
        out = x * contrast + brightness + torch.randn_like(x) * 0.1
        return out * (x.abs().sum(1, keepdim=True) > 0)  # keep the background at zero

    def adapt(self, patch):
        hp = self.hp
        with torch.no_grad():
            pseudo = 0.5 * (torch.sigmoid(self.teachers[0](patch))
                            + torch.sigmoid(self.teachers[1](patch)))
        logits = self.model(self.style_augment(patch))
        p = torch.sigmoid(logits)
        loss = (F.binary_cross_entropy_with_logits(logits, pseudo.detach())
                + hp.w_struct * (tv3d(p) + hp.w_integ * compactness3d(p)))
        self.update(loss, self.params, self.opt)
        ema_update(self.teachers[0], self.model, hp.ema_slow)
        ema_update(self.teachers[1], self.model, hp.ema_fast)


class AdaBN3d(nn.BatchNorm3d):
    """Warm-up AdaBN: blend the current statistics with the source running
    statistics and expose the alignment loss between them."""

    def __init__(self, bn, warm_n):
        super().__init__(bn.num_features, eps=bn.eps, affine=True)
        self.load_state_dict(bn.state_dict())
        self.warm_n = warm_n
        self.sample_num = 0
        self.new_sample = False
        self.bn_loss = torch.tensor(0.0)

    def forward(self, x):
        C = x.shape[1]
        if self.new_sample:
            self.sample_num += 1
            self.new_sample = False
        cur_mu = x.mean((0, 2, 3, 4), keepdim=True).detach()
        cur_var = x.var((0, 2, 3, 4), keepdim=True).detach()
        src_mu = self.running_mean.view(1, C, 1, 1, 1)
        src_var = self.running_var.view(1, C, 1, 1, 1)
        moment = 1.0 / ((np.sqrt(self.sample_num) / self.warm_n) + 1)
        mu = moment * cur_mu + (1 - moment) * src_mu
        var = moment * cur_var + (1 - moment) * src_var
        self.bn_loss = ((mu - x.mean((2, 3, 4), keepdim=True)).abs().mean()
                        + (var.sqrt() - x.std((2, 3, 4), keepdim=True)).abs().mean())
        return (((x - mu) / (var + self.eps).sqrt()) * self.weight.view(1, C, 1, 1, 1)
                + self.bias.view(1, C, 1, 1, 1))


def swap_adabn(module, warm_n):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm3d):
            setattr(module, name, AdaBN3d(child, warm_n))
        else:
            swap_adabn(child, warm_n)


class Prompt3D(nn.Module):
    """Low-frequency multiplicative input prompt: a small learnable grid
    upsampled to the input size."""

    def __init__(self, grid, channels=4):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1, channels, grid, grid, grid))

    def forward(self, x):
        field = F.interpolate(self.p, size=x.shape[2:], mode="trilinear", align_corners=False)
        return x * (1.0 + torch.tanh(field))

    def key(self):
        return self.p.detach().flatten().cpu().numpy()


class VPTTA(PatchTTA):
    HPARAMS = dict(lr=1e-3, warm_n=5, iters=1, grid=8, memory=40, neighbors=16)

    def setup(self):
        hp = self.hp
        swap_adabn(self.model, hp.warm_n)
        self.model.to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.prompt = Prompt3D(hp.grid).to(self.device)
        self.opt = torch.optim.Adam(self.prompt.parameters(), lr=hp.lr)
        self.adabns = [m for m in self.model.modules() if isinstance(m, AdaBN3d)]
        self.bank = collections.deque(maxlen=hp.memory)  # (key, prompt)

    def adapt(self, patch):
        hp = self.hp
        if len(self.bank) >= hp.neighbors:  # initialise from the nearest stored prompts
            key = self.prompt.key()
            similarity = [np.dot(k, key) / (np.linalg.norm(k) * np.linalg.norm(key) + 1e-8)
                          for k, _ in self.bank]
            nearest = np.argsort(similarity)[-hp.neighbors:]
            with torch.no_grad():
                self.prompt.p.copy_(
                    torch.stack([self.bank[j][1] for j in nearest]).mean(0).to(self.device))
        for m in self.adabns:
            m.new_sample = True
        for _ in range(hp.iters):
            self.model(self.prompt(patch))
            loss = torch.stack([m.bn_loss for m in self.adabns]).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            for m in self.adabns:
                m.new_sample = False
        self.bank.append((self.prompt.key(), self.prompt.p.detach().cpu().clone()))

    def prediction_model(self):
        return lambda window: self.model(self.prompt(window))


class DataAdaptor(nn.Module):
    def __init__(self, channels=4):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(channels, 16, 1), nn.InstanceNorm3d(16),
                                 nn.ReLU(inplace=True), nn.Conv3d(16, channels, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return x + self.net(x)


class PASS(PatchTTA):
    HPARAMS = dict(lr=1e-3, w_consistency=1.0)

    def setup(self):
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.adaptor = DataAdaptor().to(self.device)
        self.adaptor.train()
        self.opt = torch.optim.Adam(self.adaptor.parameters(), lr=self.hp.lr)

    def adapt(self, patch):
        logits = self.model(self.adaptor(patch))
        entropy = brain_entropy(logits, patch)
        axis = 2 + int(self.rng.randint(3))  # shape consistency under a random flip
        flipped = self.model(self.adaptor(torch.flip(patch, [axis])))
        consistency = F.mse_loss(torch.sigmoid(logits),
                                 torch.flip(torch.sigmoid(flipped), [axis]))
        self.update(entropy + self.hp.w_consistency * consistency,
                    self.adaptor.parameters(), self.opt)

    def prediction_model(self):
        return lambda window: self.model(self.adaptor(window))


class TestFit(PatchTTA):
    HPARAMS = dict(lr=1e-5, pseudo_thr=0.95)

    def setup(self):
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.model.train()
        self.frozen = copy.deepcopy(self.model)
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.frozen.eval()
        self.opt = torch.optim.SGD(self.model.parameters(), lr=self.hp.lr)
        self.pool = nn.AvgPool3d(2, stride=1, padding=1)

    def adapt(self, patch):
        degraded = F.interpolate(self.pool(patch), size=patch.shape[2:],
                                 mode="trilinear", align_corners=False)
        logits = self.model(degraded)
        with torch.no_grad():
            reference = self.frozen(patch)
            alphas = torch.linspace(0, 1, 21, device=self.device)
            entropy = torch.stack([entropy_map(a * logits.detach() + (1 - a) * reference).mean()
                                   for a in alphas])
            a = alphas[int(entropy.argmax())]
            pseudo = torch.sigmoid(a * logits.detach() + (1 - a) * reference)
            pseudo = (pseudo > self.hp.pseudo_thr).float()
        loss = F.binary_cross_entropy_with_logits(logits, pseudo)
        self.update(loss, self.model.parameters(), self.opt)


class TTGA(PatchTTA):
    FLIPS = ((), (2,), (3,), (4,))
    SCALES = (1.0, 1.05, 0.95)

    def setup(self):
        self.model.eval()

    def step(self, sample):
        return self.predict(sample["image"].to(self.device))

    def prediction_model(self):
        def averaged(window):
            probs = []
            for flip in self.FLIPS:
                view = torch.flip(window, list(flip)) if flip else window
                for scale in self.SCALES:
                    p = torch.sigmoid(self.model(view * scale))
                    probs.append(torch.flip(p, list(flip)) if flip else p)
            mean = torch.stack(probs).mean(0)
            return torch.log(mean.clamp(1e-6, 1 - 1e-6)) - torch.log((1 - mean).clamp(1e-6, 1 - 1e-6))
        return averaged
