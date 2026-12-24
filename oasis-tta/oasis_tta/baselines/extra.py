"""Further TTA baselines, re-implemented for 3D multi-label segmentation at batch size 1.

  rotta  : robust BatchNorm, class-balanced memory ranked by timeliness and
           uncertainty, EMA teacher
  deyo   : entropy with a 3D patch-shuffle PLPD criterion for voxel selection
           and re-weighting
  tegda  : Monte-Carlo feature dropout for prediction quality (ADIC), reliable
           feature memory, quality-weighted EMA
  sictta : single-case feature memory selected by a prediction-consistency
           criterion, similarity-weighted feature fusion (no gradient update)
  grata  : alignment of the entropy and pseudo-label gradients, with the step
           size scaled by their agreement
  drtta  : robust BatchNorm, learnable weighting of an augmentation bank,
           confidence-screened EMA self-training

Each keeps the central mechanism of the original method; these are protocol
adaptations, not claims that the original 2D or classification code supports
this setting.
"""
import collections
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import MAX_ENTROPY, configure_bn_affine, entropy_map
from ..method import PatchTTA


# ----------------------------------------------------------------- shared helpers
def brain_mask(x):
    return x.abs().sum(1) > 0


def masked_mean(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp(min=1)


def masked_bce(logits, target, mask):
    return masked_mean(F.binary_cross_entropy_with_logits(logits, target, reduction="none"), mask)


def masked_soft_dice(logits, target, mask):
    probability = torch.sigmoid(logits)
    support = mask.unsqueeze(1).float()
    dims = (0, 2, 3, 4)
    intersection = (probability * target * support).sum(dims)
    denominator = ((probability + target) * support).sum(dims)
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def update_ema(teacher, student, student_fraction):
    with torch.no_grad():
        for pt, ps in zip(teacher.parameters(), student.parameters()):
            pt.mul_(1.0 - student_fraction).add_(ps, alpha=student_fraction)


def strong_style(x):
    """Cheap differentiable 3D style perturbation."""
    b, c = x.shape[:2]
    scale = 1.0 + 0.15 * torch.randn(b, c, 1, 1, 1, device=x.device)
    shift = 0.05 * torch.randn(b, c, 1, 1, 1, device=x.device)
    out = x * scale + shift + 0.03 * torch.randn_like(x)
    return out * brain_mask(x).unsqueeze(1)


class RobustBN3d(nn.Module):
    """BatchNorm whose statistics move slowly from the source to the target."""

    def __init__(self, bn, alpha):
        super().__init__()
        self.alpha = alpha
        self.eps = bn.eps
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())
        self.register_buffer("source_mean", bn.running_mean.detach().clone())
        self.register_buffer("source_var", bn.running_var.detach().clone())

    def forward(self, x):
        if self.training:
            var, mean = torch.var_mean(x, dim=(0, 2, 3, 4), unbiased=False)
            mean = (1.0 - self.alpha) * self.source_mean + self.alpha * mean
            var = (1.0 - self.alpha) * self.source_var + self.alpha * var
            self.source_mean.copy_(mean.detach())
            self.source_var.copy_(var.detach())
        else:
            mean, var = self.source_mean, self.source_var
        shape = (1, -1, 1, 1, 1)
        out = (x - mean.view(*shape)) / torch.sqrt(var.view(*shape) + self.eps)
        return out * self.weight.view(*shape) + self.bias.view(*shape)


def swap_robust_bn(module, alpha):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm3d):
            setattr(module, name, RobustBN3d(child, alpha))
        else:
            swap_robust_bn(child, alpha)


def robust_bn_params(model):
    model.requires_grad_(False)
    params = []
    for module in model.modules():
        if isinstance(module, RobustBN3d):
            module.weight.requires_grad_(True)
            module.bias.requires_grad_(True)
            params.extend([module.weight, module.bias])
    return params


def deepest_bn(model):
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm3d)]
    widest = max(m.num_features for m in layers)
    return [m for m in layers if m.num_features == widest][-1]


class FeatureHook:
    """Captures, stochastically drops, or replaces the bottleneck feature."""

    def __init__(self, layer, dropout=0.3, memory_topk=5):
        self.mode = "pass"  # pass | dropout | replace | memory
        self.dropout = dropout
        self.memory_topk = memory_topk
        self.last = None
        self.replacement = None
        self.memory = []  # (descriptor, feature)
        layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        self.last = output.detach()
        if self.mode == "dropout":
            return F.dropout3d(output, p=self.dropout, training=True)
        if self.mode == "replace" and self.replacement is not None:
            rep = self.replacement.to(device=output.device, dtype=output.dtype)
            return rep.expand_as(output) if rep.shape[0] == 1 and output.shape[0] > 1 else rep
        if self.mode == "memory" and self.memory:
            desc = output.detach().mean(dim=(2, 3, 4))
            bank = torch.stack([item[0].to(output.device, torch.float32) for item in self.memory])
            similarity = F.cosine_similarity(desc[:1].float(), bank, dim=1)
            k = min(self.memory_topk, len(self.memory))
            values, indices = torch.topk(similarity, k)
            weights = torch.softmax(values, dim=0)
            fused = sum(weights[j] * self.memory[int(indices[j])][1].to(output.device, output.dtype)
                        for j in range(k))
            rho = float(values.mean().clamp(0.0, 0.9))
            return (1.0 - rho) * output + rho * fused.expand_as(output)
        return output

    def remember(self, feature, max_size):
        descriptor = feature.mean(dim=(2, 3, 4))[0].detach().cpu().float()
        self.memory.append((descriptor, feature[:1].detach().cpu().half()))
        if len(self.memory) > max_size:
            self.memory.pop(0)

    def fuse(self, feature, quality, topk=5):
        """Blend the current feature with its nearest memories; the lower the
        prediction quality, the more the memory is trusted."""
        if not self.memory:
            return feature.detach()
        desc = feature.mean(dim=(2, 3, 4))[0].detach().float()
        bank = torch.stack([item[0].to(desc.device) for item in self.memory])
        similarity = F.cosine_similarity(desc.unsqueeze(0), bank, dim=1)
        values, indices = torch.topk(similarity, min(topk, len(self.memory)))
        weights = torch.softmax(values, dim=0)
        fused = sum(weights[j] * self.memory[int(indices[j])][1].to(feature.device, feature.dtype)
                    for j in range(len(indices)))
        memory_fraction = 1.0 - float(np.clip(quality, 0.0, 1.0))
        return (1.0 - memory_fraction) * feature.detach() + memory_fraction * fused


# ----------------------------------------------------------------- RoTTA
class MemoryItem:
    def __init__(self, x, cls, uncertainty):
        self.x = x.detach().cpu().half()
        self.cls = int(cls)
        self.uncertainty = float(uncertainty)
        self.age = 0


class BalancedMemory:
    """Class-balanced memory; the oldest and most uncertain items leave first."""

    def __init__(self, capacity, num_classes=4):
        self.capacity = capacity
        self.num_classes = num_classes
        self.items = []

    def _score(self, item):
        return (1.0 / (1.0 + math.exp(-item.age / max(self.capacity, 1)))
                + item.uncertainty / MAX_ENTROPY)

    def add(self, item):
        for old in self.items:
            old.age += 1
        quota = max(1, self.capacity // self.num_classes)
        same = [old for old in self.items if old.cls == item.cls]
        if len(self.items) < self.capacity and len(same) < quota:
            self.items.append(item)
            return
        candidates = same
        if not candidates:
            counts = collections.Counter(old.cls for old in self.items)
            majority = max(counts, key=counts.get)
            candidates = [old for old in self.items if old.cls == majority]
        worst = max(candidates, key=self._score)
        if self._score(worst) > self._score(item):
            self.items.remove(worst)
            self.items.append(item)


class RoTTA(PatchTTA):
    HPARAMS = dict(lr=1e-4, bn_alpha=0.05, memory=16, update_frequency=8, nu=0.001)

    def setup(self):
        hp = self.hp
        swap_robust_bn(self.model, hp.bn_alpha)
        self.teacher = copy.deepcopy(self.model)
        self.params = robust_bn_params(self.model)
        self.opt = torch.optim.Adam(self.params, lr=hp.lr)
        self.memory = BalancedMemory(hp.memory)
        self.instances = 0

    @staticmethod
    def region_class(probability):
        """Pseudo-class of a patch: its innermost predicted region."""
        counts = (probability[0] > 0.5).flatten(1).sum(1)
        for cls, count in zip((3, 2, 1), counts):
            if count >= 16:
                return cls
        return 0

    def adapt(self, x):
        self.model.eval()
        self.teacher.eval()
        with torch.no_grad():
            probability = torch.sigmoid(self.teacher(x))
            logits = torch.logit(probability.clamp(1e-6, 1 - 1e-6))
            uncertainty = float(masked_mean(entropy_map(logits).sum(1), brain_mask(x)))
        self.memory.add(MemoryItem(x[0], self.region_class(probability), uncertainty))
        self.instances += 1
        if self.instances % self.hp.update_frequency:
            return

        self.model.train()
        self.teacher.train()
        self.opt.zero_grad(set_to_none=True)
        total = torch.tensor(0.0, device=x.device)
        norm = 0.0
        for item in self.memory.items:
            replay = item.x.unsqueeze(0).to(x.device, torch.float32)
            with torch.no_grad():
                pseudo = torch.sigmoid(self.teacher(replay))
            weight = math.exp(-item.age / max(self.memory.capacity, 1))
            total = total + weight * masked_bce(
                self.model(strong_style(replay)), pseudo, brain_mask(replay))
            norm += weight
        if norm > 0:
            (total / norm).backward()
            nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()
            update_ema(self.teacher, self.model, self.hp.nu)

    def prediction_model(self):
        self.teacher.eval()
        return self.teacher


# ----------------------------------------------------------------- DeYO
def split_blocks(x, grid):
    b, c, h, w, d = x.shape
    ph, pw, pd = h // grid, w // grid, d // grid
    return (x.view(b, c, grid, ph, grid, pw, grid, pd)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, grid ** 3, c, ph, pw, pd))


def merge_blocks(blocks, grid):
    b, _, c, ph, pw, pd = blocks.shape
    return (blocks.view(b, grid, grid, grid, c, ph, pw, pd)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(b, c, grid * ph, grid * pw, grid * pd))


def nested_probability(probability):
    wt = probability[:, 2]
    tc = torch.minimum(probability[:, 1], wt)
    et = torch.minimum(probability[:, 0], tc)
    return torch.stack([et, tc, wt], dim=1)


def balanced_region_masks(probability, brain, min_foreground):
    """Per region: the predicted foreground and an equally large set of the
    hardest negatives, or None when the foreground is too small."""
    supports = []
    for region in range(3):
        positive = (probability[0, region] >= 0.5) & brain[0]
        count = int(positive.sum())
        candidates = torch.nonzero((brain[0] & ~positive).flatten(), as_tuple=False).flatten()
        if count < min_foreground or len(candidates) == 0:
            supports.append(None)
            continue
        count = min(count, len(candidates))
        scores = probability[0, region].flatten()[candidates]
        negative = torch.zeros_like(positive)
        negative.flatten()[candidates[torch.topk(scores, count).indices]] = True
        supports.append((positive.detach(), negative.detach()))
    return supports


def shuffle_tumor_box(x, wt_mask, grid, margin):
    """Shuffle a grid of blocks inside the expanded box of the predicted whole tumour."""
    coordinates = torch.nonzero(wt_mask[0], as_tuple=False)
    if len(coordinates) == 0:
        return None
    bounds = []
    for axis, size in enumerate(x.shape[-3:]):
        low = max(0, int(coordinates[:, axis].min()) - margin)
        high = min(size, int(coordinates[:, axis].max()) + margin + 1)
        target = max(grid, int(math.ceil((high - low) / grid)) * grid)
        target = min(size - (size % grid), target)
        start = max(0, min(size - target, (low + high) // 2 - target // 2))
        bounds.append((start, start + target))
    (h0, h1), (w0, w1), (d0, d1) = bounds
    blocks = split_blocks(x[:, :, h0:h1, w0:w1, d0:d1], grid)
    permutation = torch.randperm(grid ** 3, device=x.device)
    shuffled = x.detach().clone()
    shuffled[:, :, h0:h1, w0:w1, d0:d1] = merge_blocks(blocks[:, permutation], grid)
    return shuffled


class DeYO(PatchTTA):
    HPARAMS = dict(lr=1e-5, margin=0.5, reweight_margin=0.4, plpd_thr=0.05, grid=4,
                   box_margin=16, min_foreground=32, w_hierarchy=0.1)

    def setup(self):
        self.params = configure_bn_affine(self.model)
        self.opt = torch.optim.SGD(self.params, lr=self.hp.lr, momentum=0.9)

    def adapt(self, x):
        hp = self.hp
        self.model.train()
        logits = self.model(x)
        probability = torch.sigmoid(logits)
        nested = nested_probability(probability)
        brain = brain_mask(x)
        supports = balanced_region_masks(nested.detach(), brain, hp.min_foreground)
        if not any(support is not None for support in supports):
            return
        shuffled = shuffle_tumor_box(x, nested[:, 2] >= 0.5, hp.grid, hp.box_margin)
        if shuffled is None:
            return
        with torch.no_grad():
            shuffled_probability = nested_probability(torch.sigmoid(self.model(shuffled)))

        entropy = entropy_map(logits) / math.log(2.0)
        losses = []
        for region, support in enumerate(supports):
            if support is None:
                continue
            positive, negative = support
            region_entropy = 0.5 * entropy[0, region][positive].mean()
            region_entropy = region_entropy + 0.5 * entropy[0, region][negative].mean()
            # PLPD: probability drop of the foreground (rise of the hard
            # negatives) once the local structure is destroyed.
            plpd = 0.5 * (nested[0, region] - shuffled_probability[0, region])[positive].mean()
            plpd = plpd + 0.5 * (shuffled_probability[0, region] - nested[0, region])[negative].mean()
            if float(region_entropy.detach()) < hp.margin and float(plpd.detach()) > hp.plpd_thr:
                weight = (torch.exp(hp.reweight_margin - region_entropy.detach())
                          + torch.exp(plpd.detach()))
                losses.append(weight * region_entropy)
        if not losses:
            return
        hierarchy = F.relu(probability[:, 0] - probability[:, 1])
        hierarchy = hierarchy + F.relu(probability[:, 1] - probability[:, 2])
        loss = torch.stack(losses).mean() + hp.w_hierarchy * masked_mean(hierarchy, brain)
        self.update(loss, self.params, self.opt)


# ----------------------------------------------------------------- TEGDA
def dice_agreement(reference, samples):
    """Region-wise agreement between one binary prediction and the Monte-Carlo ones."""
    ref = reference.float().unsqueeze(0)
    dims = (0, 1, 3, 4, 5)
    inter = (samples.float() * ref).sum(dims)
    denom = samples.float().sum(dims) + ref.expand_as(samples).sum(dims)
    return (2.0 * inter + 1.0) / (denom + 1.0)


class TEGDA(PatchTTA):
    HPARAMS = dict(lr=1e-4, mc_samples=10, dropout=0.5, memory=10, reliable_quantile=0.9)

    def setup(self):
        hp, model = self.hp, self.model
        self.teacher = copy.deepcopy(model).eval()
        self.teacher.requires_grad_(False)
        # The whole student is updated except its final segmentation layer.
        model.train()
        model.requires_grad_(True)
        for module in model.modules():
            if isinstance(module, nn.BatchNorm3d):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None
        heads = [m for m in model.modules() if isinstance(m, nn.Conv3d) and m.out_channels == 3]
        heads[-1].requires_grad_(False)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=hp.lr)
        self.hook = FeatureHook(deepest_bn(model), dropout=hp.dropout)
        self.scores = collections.deque(maxlen=40)

    def adapt(self, x):
        hp, model, hook = self.hp, self.model, self.hook
        model.train()
        hook.mode = "pass"
        deterministic = torch.sigmoid(model(x)).detach()
        feature = hook.last.detach()

        hook.mode = "dropout"
        with torch.no_grad():
            mc_prob = torch.stack([torch.sigmoid(model(x)) for _ in range(hp.mc_samples)])
        hook.mode = "pass"
        agreement = dice_agreement(deterministic > 0.5, mc_prob > 0.5)
        mean_prob = mc_prob.mean(0).clamp(1e-6, 1 - 1e-6)
        confidence = 1.0 - masked_mean(
            -(mean_prob * mean_prob.log() + (1 - mean_prob) * (1 - mean_prob).log()),
            brain_mask(x)) / math.log(2.0)
        quality = float((agreement.mean() * confidence.clamp(0, 1)).clamp(0, 1))  # ADIC

        hook.replacement = hook.fuse(feature, quality)
        hook.mode = "replace"
        with torch.no_grad():
            refined_prob = torch.sigmoid(model(x))
            teacher_prob = torch.sigmoid(self.teacher(x))
        hook.mode = "pass"
        pseudo = (0.5 * refined_prob + 0.5 * mean_prob).detach()

        logits = model(x)
        refined_loss = masked_bce(logits, pseudo, brain_mask(x))
        refined_loss = refined_loss + masked_soft_dice(logits, pseudo, brain_mask(x))
        loss = quality * refined_loss
        loss = loss + masked_bce(logits, teacher_prob.detach(), brain_mask(x))
        self.update(loss, self.params, self.opt)

        reliable = (len(self.scores) < hp.memory
                    or quality >= float(np.quantile(self.scores, hp.reliable_quantile)))
        self.scores.append(quality)
        if reliable:
            hook.remember(feature, hp.memory)
        update_ema(self.teacher, model, quality)

    def prediction_model(self):
        self.hook.mode = "pass"
        return self.model


# ----------------------------------------------------------------- SicTTA
class SicTTA(PatchTTA):
    HPARAMS = dict(memory=40)

    def setup(self):
        self.model.eval()
        self.model.requires_grad_(False)
        self.hook = FeatureHook(deepest_bn(self.model))
        self.history = collections.deque(maxlen=40)

    def is_reliable(self, x):
        """A case enters the memory when its prediction-consistency score is in
        the lowest decile of the recent history."""
        self.hook.mode = "pass"
        with torch.no_grad():
            probability = torch.sigmoid(self.model(x))[0]
        points = probability.permute(1, 2, 3, 0).reshape(-1, 3)[brain_mask(x)[0].reshape(-1)]
        if len(points) > 200:
            points = points[torch.randperm(len(points), device=points.device)[:200]]
        points = F.normalize(points, dim=1)
        q = torch.softmax(points.t().matmul(points), dim=1).clamp_min(1e-6)
        score = float(-(q * q.log()).sum(1).mean())
        history = list(self.history)
        threshold = float(np.quantile(history, 0.1)) if len(history) >= 5 else float("inf")
        self.history.append(score)
        return score <= threshold

    def adapt(self, x):
        if self.is_reliable(x):
            self.hook.remember(self.hook.last.detach(), self.hp.memory)

    def prediction_model(self):
        self.hook.mode = "memory" if self.hook.memory else "pass"
        return self.model


# ----------------------------------------------------------------- GraTa
def weak_view_pseudo_label(model, x):
    """Mean prediction over in-plane flips and rotations."""
    with torch.no_grad():
        predictions = [torch.sigmoid(model(x))]
        for dim in (3, 4):
            predictions.append(torch.flip(torch.sigmoid(model(torch.flip(x, [dim]))), [dim]))
        for turns in (1, 2, 3):
            prediction = torch.sigmoid(model(torch.rot90(x, turns, dims=(3, 4))))
            predictions.append(torch.rot90(prediction, -turns, dims=(3, 4)))
    return torch.stack(predictions).mean(0)


class GraTa(PatchTTA):
    HPARAMS = dict(lr=1e-4)

    def setup(self):
        self.params = configure_bn_affine(self.model)
        self.opt = torch.optim.Adam(self.params, lr=self.hp.lr)

    def _grads(self):
        return [None if p.grad is None else p.grad.detach().clone() for p in self.params]

    def adapt(self, x):
        model, params, opt = self.model, self.params, self.opt
        model.train()
        opt.zero_grad(set_to_none=True)
        masked_mean(entropy_map(model(x)).sum(1), brain_mask(x)).backward()  # auxiliary: entropy
        aux_grad = self._grads()
        saved = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, grad in zip(params, aux_grad):
                if grad is not None:
                    p.sub_(grad)

        opt.zero_grad(set_to_none=True)
        pseudo = weak_view_pseudo_label(model, x)
        masked_bce(model(strong_style(x)), pseudo.detach(), brain_mask(x)).backward()
        pse_grad = self._grads()
        with torch.no_grad():
            for p, value in zip(params, saved):
                p.copy_(value)

        dot = sum((a * b).sum() for a, b in zip(aux_grad, pse_grad)
                  if a is not None and b is not None)
        norm_a = torch.sqrt(sum((a * a).sum() for a in aux_grad if a is not None) + 1e-12)
        norm_b = torch.sqrt(sum((b * b).sum() for b in pse_grad if b is not None) + 1e-12)
        cosine = float((dot / (norm_a * norm_b + 1e-12)).clamp(-1, 1))
        for group in opt.param_groups:  # step size scaled by the gradient alignment
            group["lr"] = self.hp.lr * 0.25 * (cosine + 1.0) ** 2
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


# ----------------------------------------------------------------- DR-TTA
def dr_augmentation(x, index):
    """Bank of eleven 3D transforms; returns the view and the flipped axis, if any."""
    brain = brain_mask(x).unsqueeze(1)
    if index == 0:
        return x, None
    if index == 1:
        return (x + 0.03 * torch.randn_like(x)) * brain, None
    if index == 2:
        return x * 0.9, None
    if index == 3:
        return x * 1.1, None
    if index == 4:
        return (x + 0.05) * brain, None
    if index == 5:
        return (x - 0.05) * brain, None
    if index == 6:
        return F.avg_pool3d(x, 3, stride=1, padding=1), None
    if index in (7, 8, 9):
        return torch.flip(x, [index - 5]), index - 5
    small = F.interpolate(x, scale_factor=0.5, mode="trilinear", align_corners=False)
    return F.interpolate(small, size=x.shape[-3:], mode="trilinear", align_corners=False), None


class DRTTA(PatchTTA):
    HPARAMS = dict(lr=5e-4, bn_alpha=0.05, confidence=0.75, ema=0.95)

    def setup(self):
        hp = self.hp
        swap_robust_bn(self.model, hp.bn_alpha)
        self.teacher = copy.deepcopy(self.model).eval()
        self.params = robust_bn_params(self.model)
        self.policy = nn.Parameter(torch.zeros(11, device=self.device))  # augmentation weights
        self.opt = torch.optim.AdamW(self.params + [self.policy], lr=hp.lr)

    def adapt(self, x):
        hp = self.hp
        self.model.train()
        with torch.no_grad():
            self.teacher.eval()
            pseudo = torch.sigmoid(self.teacher(x))
        confidence = torch.maximum(pseudo, 1.0 - pseudo).mean(1)
        valid = brain_mask(x) & (confidence >= hp.confidence)
        if int(valid.sum()) < 128:
            return

        weights = torch.softmax(self.policy, dim=0)
        losses = []
        for index in range(11):
            view, flip_dim = dr_augmentation(x, index)
            logits = self.model(view)
            if flip_dim is not None:
                logits = torch.flip(logits, [flip_dim])
            losses.append(masked_bce(logits, pseudo.detach(), valid))
        loss = torch.stack(losses).mul(weights).sum()
        loss = loss + 0.01 * (weights * torch.log(weights + 1e-8)).sum()
        self.update(loss, self.params + [self.policy], self.opt)
        update_ema(self.teacher, self.model, 1.0 - hp.ema)

    def prediction_model(self):
        self.model.eval()
        return self.model
