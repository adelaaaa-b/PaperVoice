"""Presentation-only presets; the frozen experiment configuration stays unchanged."""
from contextlib import contextmanager
import json
from pathlib import Path
import threading
from .voice_style import BRIGHT_B, StyledAnonymizer

WEB = Path(__file__).resolve().parents[1] / "web"


def presets():
    return json.loads((WEB / "audio" / "presets.json").read_text())["voices"]


def allowed_targets():
    return {"6081", *(v["target_speaker"] for v in presets())}


class StudioEngine:
    """Serialize target overrides and restore both configuration references on errors.

    Engine.key includes target and F0 settings, so styled audio cannot reuse
    the plain voice cache. No weights or experimental configuration change.
    """
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()

    @contextmanager
    def target(self, target_speaker):
        if target_speaker not in allowed_targets():
            raise ValueError("invalid_target_speaker")
        original = self.engine.c
        anonymizer = self.engine.anon
        original_anon = anonymizer.c
        override = {**original, "target_speaker": target_speaker}
        preset = next((v for v in presets() if v["target_speaker"] == target_speaker), {})
        style = preset.get("style")
        if style not in (None, BRIGHT_B["id"]):
            raise ValueError("invalid_voice_style")
        if style:
            override["f0_transformation"] = dict(BRIGHT_B)
        self.engine.c = override
        anonymizer.c = override
        if style:
            self.engine.anon = StyledAnonymizer(anonymizer)
        try:
            yield
        finally:
            self.engine.c = original
            self.engine.anon = anonymizer
            anonymizer.c = original_anon
