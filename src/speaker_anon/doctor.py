import importlib.util
import json
import platform
from pathlib import Path
import shutil
import sys
import torch
from .asr_client import ASRClient
from .resources import FILES
from .config import digest

def doctor(c,verify_hash=False):
    root=Path(c["root"])
    lockpath=Path(c["resource_lock"])
    lock=json.loads(lockpath.read_text()).get("resources",{}) if lockpath.exists() else {}
    resources={}
    for name,_,rel,size in FILES:
        path=root/rel
        exists=path.exists()
        size_ok=exists and path.stat().st_size==size
        recorded=name in lock
        sha_ok=(digest(path)==lock[name]["sha256"]) if verify_hash and size_ok and recorded else None
        resources[name]={"exists":exists,"size_ok":size_ok,"hash_recorded":recorded,"hash_verified_now":sha_ok,
                         "ready":bool(size_ok and recorded and sha_ok is not False)}
    asr_ready,asr_detail=ASRClient(c).ready()
    deps={k:importlib.util.find_spec(k) is not None for k in ("satools","torch","torchaudio","scipy","soundfile")}
    return {"platform":platform.platform(),"architecture":platform.machine(),"python":sys.version,
            "torch":torch.__version__,"cuda_available":torch.cuda.is_available(),"cuda":torch.version.cuda,
            "free_disk_bytes":shutil.disk_usage(root).free,"dependencies":deps,"resources":resources,
            "asr":{"ready":asr_ready,"detail":asr_detail},
            "ready":all(x["ready"] for x in resources.values()) and all(deps.values()) and asr_ready,
            "model_load_status":"not_tested_by_doctor","real_inference_status":"not_tested_by_doctor",
            "note":"Readiness checks resources/dependencies, not G1/G2. No model inference is performed here."}

