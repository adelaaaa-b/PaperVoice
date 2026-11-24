import numpy as np
import pytest
import torch
from speaker_anon.f0_noise import F0GaussianNoise,utterance_seed

def test_snr_mask_and_determinism():
    x=torch.sin(torch.arange(100000,dtype=torch.float32)).reshape(1,1,-1)
    mask=torch.ones_like(x,dtype=torch.bool);mask[...,::4]=False;x[~mask]=0
    noise=F0GaussianNoise(2026,"sample");noise.set_voiced_mask(mask)
    a=noise(x);b=noise(x)
    assert torch.equal(a,b) and torch.equal(a[~mask],x[~mask])
    assert abs(noise.trace["observed_snr_db"]-15)<.15
    assert noise.trace["noise_variance"]==pytest.approx(noise.trace["signal_power"]/10**1.5)
    assert utterance_seed(2026,"a")!=utterance_seed(2026,"b")
    other=F0GaussianNoise(2027,"sample");other.set_voiced_mask(mask)
    assert not torch.equal(a,other(x))

def test_zero_noise_and_degenerate():
    x=torch.tensor([[[0.,-1.,0.,1.]]]);mask=torch.tensor([[[False,True,True,True]]])
    disabled=F0GaussianNoise(1,"x",enabled=False);disabled.set_voiced_mask(mask)
    assert torch.equal(x,disabled(x))
    noise=F0GaussianNoise(1,"x");noise.set_voiced_mask(mask)
    assert noise(x)[0,0,2]!=0  # Normalized voiced zero is not unvoiced.
    noise.set_voiced_mask(torch.zeros_like(mask))
    assert torch.equal(noise(torch.zeros_like(x)),torch.zeros_like(x))
    assert noise.trace["degenerate"]
