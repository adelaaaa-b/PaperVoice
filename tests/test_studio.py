from types import SimpleNamespace
import numpy as np
import pytest
from speaker_anon.config import load_config
from speaker_anon.pipeline import Engine
from speaker_anon.studio import StudioEngine, WEB, presets


def test_target_override_cache_isolation_and_exception_restore(tmp_path):
    config = load_config()
    original_anon_config = dict(config)
    path = tmp_path / "input.wav"
    path.write_bytes(b"same input for both targets")

    class Fake:
        c = config
        anon = SimpleNamespace(c=original_anon_config)
        prov = {"fixture": True}
        key = Engine.key

        def run(self, fail=False):
            assert self.c["target_speaker"] == self.anon.c["target_speaker"]
            if fail:
                raise RuntimeError("deliberate inference failure")
            return self.key("anonymize", path, variant="vq48")

    engine = Fake()
    studio = StudioEngine(engine)
    keys = []
    for v in presets():
        with studio.target(v["target_speaker"]):
            keys.append(engine.run())
    assert len(set(keys)) == 3
    assert engine.c is config and engine.anon.c is original_anon_config
    with pytest.raises(RuntimeError):
        with studio.target(presets()[0]["target_speaker"]):
            engine.run(fail=True)
    assert engine.c is config and engine.anon.c is original_anon_config
    assert config["target_speaker"] == "6081"
    with pytest.raises(ValueError):
        with studio.target("arbitrary-voice"):
            pass




def test_preview_provenance():
    from speaker_anon.config import digest
    for v in presets():
        assert digest(WEB / "audio" / (v["id"]+".wav")) == v["audio_sha256"]


def test_style_b_voiced_mask_cache_and_restore(tmp_path):
    import torch
    from speaker_anon.voice_style import BRIGHT_B
    config = load_config()
    original = dict(config)
    path = tmp_path / "same.wav"
    path.write_bytes(b"same sample")

    class FakeAnon:
        c = config
        def convert(self, x, variant, f0_transform=None):
            if f0_transform is None:
                return x
            f0_transform.set_voiced_mask(torch.tensor([[[True, True, True, False]]]))
            return f0_transform(x)

    anon = FakeAnon()
    class FakeEngine:
        c = config
        prov = {"fixture": True}
        key = Engine.key
        def __init__(self): self.anon = anon
        def run(self, fail=False):
            pitch = self.anon.convert(torch.tensor([[[-1., 0., 1., 0.]]]), "vq48")
            if fail: raise RuntimeError("after conversion")
            return pitch, self.key("anonymize", path, variant="vq48")

    engine = FakeEngine()
    studio = StudioEngine(engine)
    with pytest.raises(RuntimeError):
        with studio.target("4051"):
            engine.run(fail=True)
    assert engine.anon is anon and anon.c is config and engine.c is config
    with studio.target("4051"):
        styled, styled_key = engine.run()
    assert torch.allclose(styled, torch.tensor([[[1., 2.2, 3.4, 0.]]]))
    engine.c = {**config, "target_speaker": "4051"}
    plain_key = engine.key("anonymize", path, variant="vq48")
    engine.c = config
    assert plain_key != styled_key
    assert config == original and config["f0_transformation"] == ""
    with studio.target("6081"):
        plain, _ = engine.run()
    assert torch.equal(plain, torch.tensor([[[-1., 0., 1., 0.]]]))
