"""Studio voice styling, separate from the frozen paper-reproduction pipeline."""
import torch

BRIGHT_B = {
    "id": "bright_b_v1",
    "algorithm": "normalized_voiced_f0_affine_v1",
    "offset_std_units": 2.2,
    "intonation_scale": 1.2,
    "scope": "studio_only_not_paper_method",
}


class BrightPitch:
    def __init__(self):
        self.mask = None
        self.trace = None

    def set_voiced_mask(self, mask):
        self.mask = mask.detach().bool()

    def __call__(self, pitch):
        if self.mask is None or self.mask.shape != pitch.shape:
            raise ValueError("voiced_mask_shape_mismatch")
        if not torch.isfinite(pitch).all():
            raise ValueError("nonfinite_normalized_f0")
        mask = self.mask.to(pitch.device)
        out = pitch.clone()
        out[mask] = pitch[mask] * BRIGHT_B["intonation_scale"] + BRIGHT_B["offset_std_units"]
        self.trace = {**BRIGHT_B, "unvoiced_unchanged": bool(torch.equal(out[~mask], pitch[~mask])),
                      "voiced_frames": int(mask.sum()), "unvoiced_frames": int((~mask).sum())}
        return out


class StyledAnonymizer:
    """Pass a fresh voiced-only transform through the existing inference hook."""
    def __init__(self, base):
        self.base = base

    @property
    def c(self):
        return self.base.c

    def convert(self, x, variant):
        return self.base.convert(x, variant, f0_transform=BrightPitch())
