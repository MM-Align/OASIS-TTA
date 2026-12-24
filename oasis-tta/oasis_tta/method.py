"""Common interface of all test-time adaptation methods.

A method is created once per stream and receives the test volumes one by one
(batch size 1). Its state persists over the whole stream; nothing is reset
between availability states or cohorts. Labels never reach the method.
"""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from .common import random_brain_patch, sliding_window
from .models import build_segmenter, load_weights


class TTAMethod:
    HPARAMS = {}  # method hyper-parameters and their defaults

    def __init__(self, args, device, overrides=None):
        overrides = overrides or {}
        unknown = sorted(set(overrides) - set(self.HPARAMS))
        if unknown:
            raise ValueError(f"unknown hyper-parameters {unknown}; "
                             f"available: {sorted(self.HPARAMS)}")
        self.hp = SimpleNamespace(**{**self.HPARAMS, **overrides})
        self.args, self.device = args, device
        self.patch_size, self.roi = tuple(args.patch), tuple(args.roi)
        self.rng = np.random.RandomState(args.seed)
        self.model = load_weights(build_segmenter(), args.source_ckpt, device)
        self.setup()

    def setup(self):
        """Prepare models, optimisers and memories."""

    def step(self, sample):
        """Adapt on one test volume and return its binary prediction [3,H,W,D] (cpu)."""
        raise NotImplementedError

    def stats(self):
        """Short progress string for the log."""
        return ""

    def sample_patch(self, image):
        patch = random_brain_patch(image.detach().cpu().numpy(), self.patch_size, self.rng)
        return torch.from_numpy(patch).unsqueeze(0).to(self.device)

    def sliding_window(self, fn, image):
        return sliding_window(fn, image, self.roi, self.args.overlap, self.args.sw_batch_size)

    def update(self, loss, params, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()


class PatchTTA(TTAMethod):
    """Baseline template: adapt on one random brain patch, then predict the full volume."""

    def step(self, sample):
        image = sample["image"].to(self.device)
        self.adapt(self.sample_patch(image))
        return self.predict(image)

    def adapt(self, patch):
        raise NotImplementedError

    def prediction_model(self):
        """Callable window -> logits used for the final prediction."""
        return self.model

    @torch.no_grad()
    def predict(self, image):
        logits = self.sliding_window(self.prediction_model(), image)
        return (torch.sigmoid(logits) > self.args.thr).float().cpu()
