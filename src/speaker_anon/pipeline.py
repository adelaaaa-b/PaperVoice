import importlib.metadata
import json
from pathlib import Path
import random
import time
import uuid
import numpy as np
import soundfile as sf
import torch
from filelock import FileLock
from .anonymizer import Anonymizer, sync
from .asr_client import ASRClient
from .asv import ASV
from .audio import preprocess, save_audio
from .config import cache_key, digest, write_json
from .metrics import wer

def provenance(c):
    p=Path(c["resource_lock"])
    resources=json.loads(p.read_text()).get("resources",{}) if p.exists() else {}
    for name,entry in resources.items():
        if entry["path"].startswith("models/") or name.endswith("_conf"):
            resource=Path(c["root"])/entry["path"]
            if not resource.exists() or resource.stat().st_size!=entry["bytes"] or digest(resource)!=entry["sha256"]:
                raise ValueError(f"resource_integrity_failed:{name}")
    source_files=sorted(Path(__file__).parent.glob("*.py"))
    upstream=Path(c["root"])/"third_party/SA-toolkit"
    upstream_hash=cache_key(files={str(p.relative_to(upstream)):digest(p) for p in sorted(upstream.rglob("*.py"))})
    return {"source_commit":c["source_commit"],"upstream_python_sha256":upstream_hash,"adapter_sha256":cache_key(files={p.name:digest(p) for p in source_files}),
            "resources":{k:{"sha256":v["sha256"],"revision":v.get("revision"),"bytes":v["bytes"]} for k,v in resources.items()},
            "packages":{k:importlib.metadata.version(k) for k in ("torch","torchaudio","numpy","scipy","soundfile")},
            "device":c["device"],"torch_cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name() if torch.cuda.is_available() else None}

class Engine:
    def __init__(self,c):
        self.c=c
        random.seed(c["seed"])
        np.random.seed(c["seed"])
        torch.manual_seed(c["seed"])
        self.anon=Anonymizer(c)
        self.asr=ASRClient(c)
        self.asv=ASV(c)
        self.cache=Path(c["output_dir"])/"cache"
        self.cache.mkdir(parents=True,exist_ok=True)
        self.prov=provenance(c)
        ready,details=self.asr.ready()
        self.prov["asr_evaluator"]=details.get("provenance",{"status":"unavailable"})
        self.asr_startup_seconds=details.get("load_seconds")

    def guard(self):
        # All official entry points share this process lock, including CPU fallback.
        return FileLock(str(Path(self.c["output_dir"])/"compute.lock"))

    def key(self,kind,path,**extra):
        return cache_key(kind=kind,input_sha256=digest(path),provenance=self.prov,
            preprocessing={k:self.c[k] for k in ("sample_rate","output_subtype","normalization_version","silence_rms")},
            target=self.c["target_speaker"],f0=self.c["f0_transformation"],seed=self.c["seed"],**extra)

    def convert_saved(self,path,variant,dest):
        key=self.key("anonymize",path,variant=variant)
        cache=self.cache/key
        meta=cache.with_suffix(".json")
        wav=cache.with_suffix(".wav")
        if self.c["cache"] and meta.exists() and wav.exists():
            old=json.loads(meta.read_text())
            if old["audio_sha256"]==digest(wav):
                x,_=sf.read(wav,dtype="float32")
                audio=save_audio(dest,x,self.c)
                return {"audio":audio,"trace":old["trace"],"timings":{"cache_hit":True,"load_seconds":0,"anonymization_seconds":0},"cache_key":key}
        x,sr=sf.read(path,dtype="float32")
        if sr!=16000 or x.ndim!=1:
            raise ValueError("anonymizer_requires_standard_saved_audio")
        out,trace,timings=self.anon.convert(x[None,:],variant)
        audio=save_audio(dest,out,self.c)
        timings["cache_hit"]=False
        if self.c["cache"]:
            save_audio(wav,out,self.c)
            write_json(meta,{"trace":trace,"audio_sha256":digest(wav)})
        return {"audio":audio,"trace":trace,"timings":timings,"cache_key":key}

    def evaluate_saved(self,path,reference=None,do_asr=True):
        out={"transcript":None,"wer":None,"wer_counts":None,"wer_reason":"asr_not_run",
             "asv_similarity_to_original":None,"asv_reason":None,"timings":{},"errors":[]}
        embedding=None
        for kind in (("asr","asv") if do_asr else ("asv",)):
            start=time.perf_counter()
            cp=self.cache/(self.key(kind,path)+".json")
            hit=False
            try:
                if self.c["cache"] and cp.exists():
                    data=json.loads(cp.read_text())
                    hit=True
                elif kind=="asr":
                    data={"transcript":self.asr.transcribe(path)}
                else:
                    data={"embedding":self.asv.embed(path).tolist()}
                if not hit and self.c["cache"]:
                    write_json(cp,data)
                if kind=="asr":
                    out["transcript"]=data["transcript"]
                    # Counts are intentionally recomputed against the current reference.
                    out.update(wer(reference,data["transcript"]))
                else:
                    embedding=np.array(data["embedding"],dtype=np.float32)
            except Exception as e:
                out["errors"].append({"component":kind,"code":f"{kind}_failed","detail":str(e)})
                out["wer_reason" if kind=="asr" else "asv_reason"]=f"{kind}_failed"
            sync(self.c["device"])
            out["timings"][kind]={"seconds":time.perf_counter()-start,"cache_hit":hit}
            if kind=="asv":
                out["timings"][kind]["load_seconds"]=0.0 if hit else getattr(self.asv,"last_load_seconds",0.0)
            else:
                out["timings"][kind]["worker_startup_seconds"]=self.asr_startup_seconds
        return out,embedding

    def run(self,input_path,variant="both",reference=None,outdir=None,job_id=None,progress=None,queue_seconds=0,figures=False,api_urls=False):
        if variant not in ("both","vq48","no_vq"):
            raise ValueError("invalid_variant")
        job_id=job_id or uuid.uuid4().hex
        outdir=Path(outdir or Path(self.c["output_dir"])/"jobs"/job_id)
        outdir.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter()
        result={"schema_version":"1.0","job_id":job_id,"status":"running","stage":"preprocess",
                "input_metadata":{},"parameters":{k:self.c[k] for k in ("sample_rate","batch_size","target_speaker","f0_transformation","seed","device","output_subtype")},
                "original":None,"variants":{},"timings":{"queue_seconds":queue_seconds},"artifacts":{},
                "warnings":[],"errors":[],"provenance":self.prov}
        def stage(s):
            result["stage"]=s
            write_json(outdir/"result.json",result)
            if progress:
                progress(s)
        def artifact(key,name,mime):
            result["artifacts"][key]={"relative_path":name,"content_type":mime}
            return {"artifact_key":key,"audio_url":f"/api/jobs/{job_id}/files/{key}" if api_urls else None}
        with self.guard():
            try:
                stage("preprocess")
                ts=time.perf_counter()
                x,meta=preprocess(input_path,self.c)
                result["input_metadata"]=meta
                original=outdir/"original.wav"
                result["original"]={"audio":save_audio(original,x,self.c),**artifact("original_audio","original.wav","audio/wav")}
                result["timings"]["preprocess_seconds"]=time.perf_counter()-ts
                for v in (["vq48","no_vq"] if variant=="both" else [variant]):
                    stage(f"anonymize_{v}")
                    try:
                        result["variants"][v]={**self.convert_saved(original,v,outdir/f"{v}.wav"),**artifact(f"{v}_audio",f"{v}.wav","audio/wav")}
                    except Exception as e:
                        result["variants"][v]={"status":"failed","transcript":None,"wer":None,"wer_counts":None,"asv_similarity_to_original":None,"reason":"anonymization_failed"}
                        result["errors"].append({"component":v,"code":"anonymization_failed","detail":str(e)})
                embeddings={}
                for name,item in [("original",result["original"]),*result["variants"].items()]:
                    if "artifact_key" not in item:
                        continue
                    stage(f"evaluate_{name}")
                    evaluation,embedding=self.evaluate_saved(outdir/f"{name}.wav",reference)
                    item["evaluation_timings"]=evaluation.pop("timings")
                    item.update(evaluation)
                    result["errors"].extend({**e,"condition":name} for e in evaluation["errors"])
                    if embedding is not None:
                        embeddings[name]=embedding
                if "original" in embeddings:
                    for v in result["variants"]:
                        if v in embeddings:
                            result["variants"][v]["asv_similarity_to_original"]=float(np.dot(embeddings["original"],embeddings[v]))
                else:
                    for item in result["variants"].values():
                        if "artifact_key" in item and item.get("asv_reason") is None:
                            item["asv_reason"]="original_embedding_unavailable"
                result["original"]["asv_similarity_reason"]="self_comparison_not_applicable"
                if embeddings:
                    np.savez(outdir/"embeddings.npz",**embeddings)
                    artifact("embeddings","embeddings.npz","application/octet-stream")
                if figures:
                    self.plot_case(outdir,result)
                    artifact("waveform","waveform.png","image/png")
                result["status"]="partial" if result["errors"] else "succeeded"
                result["warnings"].append("Waveform change and single-pair similarity are not proof of anonymity; no EER is computed for a single job.")
            except Exception as e:
                result["status"]="partial" if result["original"] else "failed"
                result["errors"].append({"component":result["stage"],"code":"pipeline_failed","detail":str(e)})
            result["stage"]="finished"
            result["timings"]["total_seconds"]=time.perf_counter()-start
            artifact("result","result.json","application/json")
            write_json(outdir/"result.json",result)
        return result

    def plot_case(self,outdir,result):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        conditions=[n for n in ("original","no_vq","vq48") if (outdir/f"{n}.wav").exists()]
        fig,axes=plt.subplots(len(conditions),1,figsize=(10,2*len(conditions)),squeeze=False,sharex=True,sharey=True)
        for ax,n in zip(axes[:,0],conditions):
            x,sr=sf.read(outdir/f"{n}.wav")
            ax.plot(np.arange(len(x))/sr,x,lw=.3)
            ax.set_ylabel(n)
        axes[-1,0].set_xlabel("Time (s); waveform is not privacy evidence")
        fig.tight_layout()
        fig.savefig(outdir/"waveform.png",dpi=120)
        plt.close(fig)
