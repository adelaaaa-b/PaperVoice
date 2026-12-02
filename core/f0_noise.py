"""Explicit operationalization of paper AWGN SNR on the released model's F0.

This is NOT the upstream awgn_15 noise-power parameter, nor an exact recovery
of the paper's target-speaker F0 statistics (absent from this model pipeline).
"""
import hashlib
import math
import torch

ALGORITHM = "normalized_voiced_f0_expected_snr_v1"

def utterance_seed(seed, utterance_id):
    text=f"{ALGORITHM}:{seed}:{utterance_id}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8],"big") % (2**63-1)

class F0GaussianNoise:
    def __init__(self, seed, utterance_id, snr_db=15.0, enabled=True):
        if not math.isfinite(snr_db):
            raise ValueError("finite_snr_required")
        self.seed=utterance_seed(seed,utterance_id)
        self.snr_db,self.enabled=snr_db,enabled
        self.mask=None
        self.trace=None

    def set_voiced_mask(self, mask):
        self.mask=mask.detach().cpu().bool()

    def __call__(self, pitch):
        if self.mask is None or self.mask.shape != pitch.shape:
            raise ValueError("voiced_mask_shape_mismatch")
        if not torch.isfinite(pitch).all():
            raise ValueError("nonfinite_normalized_f0")
        clean=pitch.detach().cpu().clone()
        mask=self.mask
        if torch.any(clean[~mask] != 0):
            raise ValueError("unvoiced_normalization_changed")
        power=clean[mask].double().square().mean().item() if mask.any() else 0.0
        variance=power/(10.0**(self.snr_db/10.0)) if self.enabled else 0.0
        generator=torch.Generator(device="cpu").manual_seed(self.seed)
        noise=torch.zeros_like(clean)
        # Independent zero-mean Gaussian draws; don't force finite-sample SNR,
        # which would alter the distribution. Record observed SNR separately.
        if variance>0:
            noise[mask]=torch.randn(int(mask.sum()),generator=generator,dtype=clean.dtype)*math.sqrt(variance)
        noisy=clean+noise
        noise_power=noise[mask].double().square().mean().item() if mask.any() else 0.0
        self.trace={"algorithm":ALGORITHM,"rng_seed":self.seed,"enabled":self.enabled,
            "target_snr_db":self.snr_db,"signal_power":power,"noise_variance":variance,
            "observed_noise_power":noise_power,
            "observed_snr_db":10*math.log10(power/noise_power) if power>0 and noise_power>0 else None,
            "voiced_frames":int(mask.sum()),"unvoiced_frames":int((~mask).sum()),
            "unvoiced_unchanged":bool(torch.equal(clean[~mask],noisy[~mask])),
            "degenerate":power<=0,"normalized_f0":clean.reshape(-1).tolist(),
            "noisy_normalized_f0":noisy.reshape(-1).tolist(),"voiced_mask":mask.reshape(-1).tolist()}
        return noisy.to(device=pitch.device,dtype=pitch.dtype)
