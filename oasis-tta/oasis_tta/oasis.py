"""OASIS-TTA.

For every test volume x with availability vector m (batch size 1, no reset):

  CMIR  cross-modal information recovery: a frozen completion network G fills
        the missing sequences,  x_hat = m * x + (1 - m) * G([x, m]).
  OSSA  observability-aware safe structural adaptation: one update of the
        Student's BatchNorm affine parameters on a patch of x_hat. Hard
        pseudo-labels of an EMA Teacher are weighted per region by the
        observability o_r (fraction of the region's defining sequences that
        are available), plus a structural prior (total variation + compactness).
  HREF  two-level region-evidence fusion, then Region Refinement:
          p_ref = RF(Anchor(x_hat), Anchor(x))      frozen reference
          p     = RF(Student(x_hat), p_ref)         adaptation overrides the
                                                    reference only where its
                                                    regional evidence is stronger
        Refinement = nested hierarchy ET <= TC <= WT, state-dependent
        thresholds, empty-region rescue, calibrated presence rescue and
        NRPP (an ET seed inside TC when T1Gd is missing).

Anchor (source segmenter), G and the presence calibrator are frozen and were
obtained on source data only; target labels are never used.
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .common import compactness3d, configure_bn_affine, ema_update, tv3d
from .method import TTAMethod
from .models import build_cmir, build_segmenter, freeze, load_weights
from .presence import PresenceCalibrator, extract_features, presence_rescue

# Sequences that define each region (0 = T1, 1 = T1Gd, 2 = T2, 3 = FLAIR).
REGION_KEY_MODALITIES = {"ET": (1,), "TC": (1, 2), "WT": (2, 3)}


def observability(state):
    """o_r in [0,1] for ET, TC, WT: available fraction of the defining sequences."""
    return torch.tensor([float(np.mean([state[k] for k in keys]))
                         for keys in REGION_KEY_MODALITIES.values()])


@torch.no_grad()
def complete(cmir, x, mask, sliding_window):
    """CMIR: keep the acquired sequences and fill the missing ones with G.

    x: zero-filled volume [4,H,W,D]; mask: availability [4,1,1,1];
    sliding_window(fn, volume) runs fn over the full volume.
    """
    def generator(window):
        m = mask.view(1, 4, 1, 1, 1).expand(window.shape[0], 4, *window.shape[2:])
        return cmir(torch.cat([window, m], dim=1))
    return x * mask + sliding_window(generator, x) * (1 - mask)


def region_evidence(prob, brain, top_fraction=1e-3, min_topk=64):
    """Foreground evidence per region: mean of the top-k probabilities in the brain.

    A whole-brain confidence would rate an empty prediction as highly reliable,
    because nearly every voxel is confidently background; the top foreground
    probabilities are region specific and preserve small lesions.
    """
    valid = brain.bool()
    scores = []
    for c in range(prob.shape[0]):
        values = prob[c][valid]
        if values.numel() == 0:
            scores.append(prob.new_tensor(0.0))
            continue
        k = min(values.numel(), max(min_topk, int(values.numel() * top_fraction)))
        scores.append(values.topk(k, sorted=False).values.mean())
    return torch.stack(scores)


def region_fuse(pa, pb, brain, sharpness):
    """RF: blend two probability maps with one evidence gate per region."""
    gate = torch.sigmoid(sharpness * (region_evidence(pa, brain) - region_evidence(pb, brain)))
    gate = gate.view(-1, 1, 1, 1)
    return gate * pa + (1 - gate) * pb


def enforce_hierarchy(prob):
    """Project probabilities onto the nesting ET <= TC <= WT."""
    out = prob.clone()
    out[1] = torch.maximum(out[1], out[0])
    out[2] = torch.maximum(out[2], out[1])
    return out


def ossa_loss(logit, teacher_prob, obs, pos_thr, w_struct, w_integ):
    """Observability-weighted hard pseudo-label loss plus the structural prior."""
    target = (teacher_prob >= pos_thr).float()
    bce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    p = torch.sigmoid(logit)
    return (bce * obs.view(1, 3, 1, 1, 1)).mean() + w_struct * (tv3d(p) + w_integ * compactness3d(p))


def binarize_with_empty_rescue(prob, candidates, thresholds, rescue_peak, rescue_min_voxels):
    """Threshold the fused map; a region left empty is taken from the path with
    the strongest evidence, if that path is confident enough."""
    pred = prob > thresholds.view(-1, 1, 1, 1)
    rescued = 0
    for c in range(prob.shape[0]):
        if pred[c].any():
            continue
        best_mask, best_score = None, -1.0
        for cand in candidates:
            mask = cand[c] > thresholds[c]
            if int(mask.sum().item()) < rescue_min_voxels:
                continue
            if float(cand[c].max().item()) < rescue_peak:
                continue
            score = float(cand[c][mask].mean().item())
            if score > best_score:
                best_mask, best_score = mask, score
        if best_mask is not None:
            pred[c] = best_mask
            rescued += 1
    pred[1] |= pred[0]
    pred[2] |= pred[1]
    return pred.float(), rescued


def nrpp(pred, prob, seed_radius, min_tc_voxels):
    """Nested region presence projection for an unobservable ET (T1Gd missing).

    If ET is empty while TC exists, a compact ET seed is placed inside TC at
    the peak of the fused ET probability. ET is nested in TC, so the seed lies
    close to the true ET. TC, WT and a non-empty ET are never changed.
    """
    tc = pred[1].bool()
    if pred[0].any() or int(tc.sum().item()) < min_tc_voxels:
        return pred, 0
    et_prob = prob[0] * tc.float()
    i, j, k = (int(v) for v in np.unravel_index(int(torch.argmax(et_prob).item()), et_prob.shape))
    seed = torch.zeros_like(tc)
    seed[max(0, i - seed_radius):i + seed_radius + 1,
         max(0, j - seed_radius):j + seed_radius + 1,
         max(0, k - seed_radius):k + seed_radius + 1] = True
    seed &= tc
    if not seed.any():
        return pred, 0
    pred[0] = seed.float()
    return pred, 1


class OASIS(TTAMethod):
    HPARAMS = dict(
        # OSSA
        lr=1e-4,                 # Adam on the Student's BatchNorm affine parameters
        ema=0.99,                # Teacher momentum
        pos_thr=0.9,             # hard pseudo-label threshold tau
        w_struct=0.1,            # weight of the structural prior
        w_integ=0.1,             # weight of compactness inside the structural prior
        # HREF
        fuse_k=10.0,             # sharpness kappa of the regional evidence gate
        # Region Refinement
        missing_thr=(0.3, 0.4, 0.4),   # ET, TC, WT thresholds for incomplete inputs
        rescue_peak=0.65,
        rescue_min_voxels=8,
        presence_min_score=0.5,
        presence_low_thr=0.1,
        presence_min_voxels=8,
        nrpp_radius=2,
        nrpp_min_tc=27,
    )

    def setup(self):
        args, hp = self.args, self.hp
        self.student = self.model
        self.anchor = freeze(load_weights(build_segmenter(), args.source_ckpt, self.device))
        self.params = configure_bn_affine(self.student)
        self.opt = torch.optim.Adam(self.params, lr=hp.lr)
        self.teacher = copy.deepcopy(self.student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.cmir = freeze(load_weights(build_cmir(), args.cmir_ckpt, self.device))
        self.calibrator = PresenceCalibrator(args.presence_ckpt)
        self.presence_thr = np.maximum(self.calibrator.threshold, hp.presence_min_score)
        self.full_thr = torch.tensor([args.thr] * 3, device=self.device)
        self.missing_thr = torch.tensor(hp.missing_thr, device=self.device)
        self.counts = dict(updates=0, empty_rescue=0, presence_rescue=0, nrpp=0)

    def stats(self):
        return " ".join(f"{k}={v}" for k, v in self.counts.items())

    @torch.no_grad()
    def probability(self, model, x):
        return torch.sigmoid(self.sliding_window(model, x))

    def adapt(self, x_hat, obs):
        """OSSA: one Student update on a random brain patch of the completed volume."""
        hp = self.hp
        patch = self.sample_patch(x_hat)
        with torch.no_grad():
            teacher_prob = torch.sigmoid(self.teacher(patch))
        loss = ossa_loss(self.student(patch), teacher_prob, obs,
                         hp.pos_thr, hp.w_struct, hp.w_integ)
        self.update(loss, self.params, self.opt)
        ema_update(self.teacher, self.student, hp.ema)
        self.counts["updates"] += 1

    def step(self, sample):
        hp = self.hp
        x = sample["image"].to(self.device)
        state = sample["mask"]
        mask = state.to(self.device).view(4, 1, 1, 1)
        brain = (x.abs().sum(0) > 0).float()

        x_hat = complete(self.cmir, x, mask, self.sliding_window)
        if bool((x_hat.abs().sum(0) > 0).any()):
            self.adapt(x_hat, observability(state.numpy()).to(self.device))

        with torch.no_grad():
            p_cmp = self.probability(self.anchor, x_hat)
            p_raw = self.probability(self.anchor, x)
            p_ref = region_fuse(p_cmp, p_raw, brain, hp.fuse_k)
            p_stu = self.probability(self.student, x_hat)
            prob = enforce_hierarchy(region_fuse(p_stu, p_ref, brain, hp.fuse_k))

            thresholds = self.missing_thr if sample["n_missing"] else self.full_thr
            pred, rescued = binarize_with_empty_rescue(
                prob, [p_stu, p_cmp, p_raw], thresholds, hp.rescue_peak, hp.rescue_min_voxels)
            self.counts["empty_rescue"] += rescued

            frozen = [p_cmp, p_raw, p_ref]
            scores = self.calibrator.predict(extract_features(*frozen, state, brain))
            pred, rescued = presence_rescue(
                pred, frozen, scores, self.presence_thr, brain,
                low_threshold=hp.presence_low_thr, min_voxels=hp.presence_min_voxels)
            self.counts["presence_rescue"] += rescued

            if int(state[1].item()) == 0:  # T1Gd missing
                pred, fired = nrpp(pred, prob, hp.nrpp_radius, hp.nrpp_min_tc)
                self.counts["nrpp"] += fired
        return pred.cpu()
