import hashlib
import json
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    os.replace(tmp, path)

def load_config(path=None):
    p = (ROOT / Path(path or os.environ.get("N015_CONFIG", ROOT / "configs/phase1.yaml"))).resolve()
    c = yaml.safe_load(p.read_text())
    c["root"] = str(ROOT)
    c["config_path"] = str(p)
    assert c["target_speaker"] == "6081" and isinstance(c["target_speaker"], str)
    assert c["batch_size"] == 1 and c["sample_rate"] == 16000
    assert c["f0_transformation"] == ""
    for k in ("models_dir", "data_dir", "output_dir", "resource_lock"):
        c[k] = str((ROOT / c[k]).resolve())
    return c

def cache_key(**values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()

