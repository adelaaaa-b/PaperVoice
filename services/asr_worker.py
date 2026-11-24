"""Persistent private SpeechBrain worker. Only local, pinned resources are loaded."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import asyncio
from contextlib import asynccontextmanager
import io
import importlib.metadata
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from speaker_anon.config import load_config, write_json, digest

def load_asr(c):
    sb=Path(c["models_dir"])/"asr/speechbrain"
    base=Path(c["models_dir"])/"asr/base"
    required=[sb/n for n in ("hyperparams.yaml","asr.ckpt","wav2vec2.ckpt","tokenizer.ckpt")]
    required += [base/n for n in ("config.json","pytorch_model.bin","preprocessor_config.json")]
    missing=[str(p.relative_to(Path(c["models_dir"]))) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("ASR resources missing: "+", ".join(missing))
    text=(sb/"hyperparams.yaml").read_text()
    # Preserve the released greedy architecture/decoder. Only resource locations change.
    text=text.replace("https://huggingface.co/speechbrain/asr-wav2vec2-librispeech/resolve/main",sb.as_posix())
    text=text.replace("speechbrain/asr-wav2vec2-librispeech",sb.as_posix())
    text=text.replace("facebook/wav2vec2-large-960h-lv60-self",base.as_posix())
    text=text.replace("save_path: model_checkpoints", "save_path: " + (sb/"base_cache").as_posix())
    local=sb/"hyperparams.local.yaml"
    local.write_text(text)
    from speechbrain.inference.ASR import EncoderASR
    model=EncoderASR.from_hparams(source=str(sb),hparams_file=local.name,
        savedir=str(sb/"runtime"),run_opts={"device":c["asr_device"]})
    # SpeechBrain's default transfer is non-strict. Require complete fine-tuned
    # checkpoints so base-model initialization warnings cannot hide random weights.
    checks={}
    for name in ("wav2vec2","asr"):
        weights=torch.load(sb/f"{name}.ckpt",map_location="cpu",weights_only=False)
        incompatible=model.hparams.pretrainer.loadables[name].load_state_dict(weights,strict=True)
        checks[name]={"checkpoint_tensors":len(weights),"missing":incompatible.missing_keys,"unexpected":incompatible.unexpected_keys}
        del weights
    write_json(Path(c["root"])/"reports/asr-checkpoint-validation.json",checks)
    return model

@asynccontextmanager
async def lifespan(app):
    c=load_config()
    app.state.model=None
    app.state.error=None
    app.state.lock=asyncio.Lock()
    started=time.perf_counter()
    try:
        app.state.model=await asyncio.to_thread(load_asr,c)
    except Exception as e:
        app.state.error=f"{type(e).__name__}: {e}"
    app.state.load_seconds=time.perf_counter()-started
    app.state.provenance={"worker_sha256":digest(__file__),"decoder":"released_ctc_greedy",
        "device":c["asr_device"],"packages":{k:importlib.metadata.version(k) for k in ("torch","torchaudio","speechbrain","transformers","huggingface_hub")}}
    write_json(Path(c["root"])/"reports/asr-worker-startup.json",{
        "ready":app.state.model is not None,"error":app.state.error,"load_seconds":app.state.load_seconds,
        "device":c["asr_device"],"offline":True})
    yield

app=FastAPI(title="Private N015 SpeechBrain worker",lifespan=lifespan)

@app.get("/readyz")
def ready():
    ok=app.state.model is not None
    return JSONResponse({"ready":ok,"error":app.state.error,"load_seconds":app.state.load_seconds,"provenance":app.state.provenance},status_code=200 if ok else 503)

@app.post("/transcribe")
async def transcribe(file:UploadFile=File(...)):
    if app.state.model is None:
        raise HTTPException(503,"ASR_not_ready")
    data=await file.read(10485761)
    await file.close()
    if len(data)>10485760:
        raise HTTPException(413,"file_too_large")
    try:
        x,sr=sf.read(io.BytesIO(data),dtype="float32")
        if sr!=16000 or x.ndim!=1 or not 48000<=len(x)<=320000:
            raise ValueError()
        wav=torch.from_numpy(x).unsqueeze(0)
        if not torch.isfinite(wav).all():
            raise ValueError()
    except Exception:
        raise HTTPException(422,"invalid_standard_audio")
    def run():
        with torch.inference_mode():
            text,_=app.state.model.transcribe_batch(wav,torch.ones(1))
        return text[0]
    async with app.state.lock:
        started=time.perf_counter()
        text=await asyncio.to_thread(run)
    return {"transcript":text,"seconds":time.perf_counter()-started,"decoder":"released_greedy"}

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8001,workers=1)

