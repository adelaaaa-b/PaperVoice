from collections import Counter
import csv
import datetime
import json
from pathlib import Path
import shutil
import time
import numpy as np
import yaml
from .audio import preprocess, save_audio
from .config import digest, write_json
from .dataset import read_manifest, validate_manifest, write_csv
from .doctor import doctor
from .metrics import corpus_wer, eer, enroll
from .pipeline import Engine
from .evidence import validate_coverage

PROTOCOLS=[("OO","original","original"),("OA_no_vq","original","no_vq"),("AA_no_vq","no_vq","no_vq"),
           ("OA_vq48","original","vq48"),("AA_vq48","vq48","vq48")]

def build_trials(rows):
    speakers={r["speaker_id"]:r["sex"] for r in rows}
    trials=[]
    for protocol,reg,probe in PROTOCOLS:
        for row in rows:
            if row["role"]!="test":
                continue
            for sid in sorted(s for s,sex in speakers.items() if sex==row["sex"]):
                trials.append({"protocol":protocol,"enroll_condition":reg,"test_condition":probe,"sex":row["sex"],
                    "enroll_speaker_id":sid,"test_utterance_id":row["utterance_id"],"test_speaker_id":row["speaker_id"],
                    "label":int(sid==row["speaker_id"])})
    return trials

def recompute(run_dir):
    run=Path(run_dir)
    asr=[json.loads(x) for x in (run/"asr_results.jsonl").read_text().splitlines() if x.strip()]
    scores=read_manifest(run/"scores.csv")
    trials=read_manifest(run/"trials.csv")
    manifest=read_manifest(run/"manifest.csv")
    metrics={"schema_version":"1.0","manifest_sha256":digest(run/"manifest.csv"),"wer":{},"eer":{},"coverage":{}}
    for condition in ("original","no_vq","vq48"):
        metrics["wer"][condition]=corpus_wer([x for x in asr if x["condition"]==condition])
    for protocol,_,_ in PROTOCOLS:
        groups={}
        for sex in ("M","F"):
            actual=[s for s in scores if s["protocol"]==protocol and s["sex"]==sex]
            expected=[t for t in trials if t["protocol"]==protocol and t["sex"]==sex]
            groups[sex]=eer([float(s["score"]) for s in actual],[int(s["label"]) for s in actual])
            groups[sex].update(expected_trials=len(expected),evaluated_trials=len(actual),coverage=len(actual)/len(expected) if expected else 0)
        groups["sex_macro_eer"]=float(np.mean([groups[s]["eer"] for s in ("M","F")])) if all(groups[s]["eer"] is not None for s in ("M","F")) else None
        metrics["eer"][protocol]=groups
    formal=len(manifest)==200 and all(r["split"]=="test-clean" for r in manifest) and Counter({r["speaker_id"]:r["sex"] for r in manifest}.values())=={"M":10,"F":10}
    failures=json.loads((run/"failure_report.json").read_text())
    counts=json.loads((run/"execution_counts.json").read_text())
    complete=not failures and all(v["evaluated"]==140 for v in metrics["wer"].values()) and len(scores)==7000
    if complete:
        validate_coverage(manifest,asr,scores,trials,("original","no_vq","vq48"),PROTOCOLS)
        complete=all(counts[k]["completed"]==n and counts[k]["requested"]==n
                     for k,n in (("anonymization",400),("asr",420),("asv",600)))
    metrics.update(protocol_scope="formal_mini" if formal else "development_only",G2_PASS=bool(formal and complete),
        execution_counts=counts,failures=len(failures),sample_count=len(manifest),speaker_count=len(set(r["speaker_id"] for r in manifest)),
        status="complete" if not failures else "partial",note="Fixed public ASV/ASR; not retrained informed attackers. EER summary is the male/female macro mean.")
    write_json(run/"metrics.json",metrics)
    return metrics

def evaluate(c,manifest,run_dir=None,allow_partial=False):
    rows=read_manifest(manifest)
    validate_manifest(rows,c)
    if not allow_partial:
        readiness=doctor(c)
        if not readiness["ready"]:
            raise RuntimeError("benchmark_preflight_not_ready: run doctor; use --allow-partial only for development diagnostics")
    run=Path(run_dir or Path(c["output_dir"])/"benchmarks"/datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    run.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(manifest,run/"manifest.csv")
    (run/"run_config.yaml").write_text(yaml.safe_dump(c,sort_keys=True))
    engine=Engine(c)
    write_json(run/"provenance.json",engine.prov)
    failures=[]
    counts={"anonymization":{"requested":len(rows)*2,"completed":0,"cache_hits":0},
            "asr":{"requested":sum(r["role"]=="test" for r in rows)*3,"completed":0,"cache_hits":0},
            "asv":{"requested":len(rows)*3,"completed":0,"cache_hits":0}}
    paths={}
    embeddings={}
    asr_rows=[]
    started=time.perf_counter()
    with engine.guard():
        for row in rows:
            uid=row["utterance_id"]
            try:
                x,_=preprocess(Path(c["root"])/row["path"],c)
                p=run/"audio/original"/f"{uid}.wav"
                save_audio(p,x,c)
                paths[("original",uid)]=p
            except Exception as e:
                failures.append({"utterance_id":uid,"condition":"original","component":"preprocess","error":str(e)})
        # One full pass per model, avoiding 400 expensive checkpoint reloads.
        for variant in ("vq48","no_vq"):
            for index,row in enumerate(rows):
                uid=row["utterance_id"]
                original=paths.get(("original",uid))
                if original is None:
                    continue
                try:
                    p=run/"audio"/variant/f"{uid}.wav"
                    result=engine.convert_saved(original,variant,p)
                    paths[(variant,uid)]=p
                    counts["anonymization"]["completed"]+=1
                    counts["anonymization"]["cache_hits"]+=int(result["timings"]["cache_hit"])
                    write_json(run/"traces"/variant/f"{uid}.json",result)
                except Exception as e:
                    failures.append({"utterance_id":uid,"condition":variant,"component":"anonymization","error":str(e)})
                write_json(run/"progress.json",{"stage":f"anonymize_{variant}","done":index+1,"total":len(rows)})
        for condition in ("original","no_vq","vq48"):
            for index,row in enumerate(rows):
                uid=row["utterance_id"]
                p=paths.get((condition,uid))
                is_test=row["role"]=="test"
                if p is None:
                    result={"wer_counts":None,"wer":None,"transcript":None,"wer_reason":"audio_unavailable"}
                else:
                    result,embedding=engine.evaluate_saved(p,row["reference_text"],do_asr=is_test)
                    for err in result["errors"]:
                        failures.append({"utterance_id":uid,"condition":condition,**err})
                    if embedding is not None:
                        embeddings[f"{condition}__{uid}"]=embedding
                        counts["asv"]["completed"]+=1
                        counts["asv"]["cache_hits"]+=int(result["timings"]["asv"]["cache_hit"])
                    if is_test and result["transcript"] is not None:
                        counts["asr"]["completed"]+=1
                        counts["asr"]["cache_hits"]+=int(result["timings"]["asr"]["cache_hit"])
                if is_test:
                    asr_rows.append({"utterance_id":uid,"speaker_id":row["speaker_id"],"condition":condition,
                        "reference_text":row["reference_text"],**result})
                write_json(run/"progress.json",{"stage":f"evaluate_{condition}","done":index+1,"total":len(rows)})
    np.savez(run/"embeddings.npz",**embeddings)
    (run/"asr_results.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in asr_rows))
    trials=build_trials(rows)
    fields=list(trials[0]) if trials else ["protocol","enroll_condition","test_condition","sex","enroll_speaker_id","test_utterance_id","test_speaker_id","label"]
    write_csv(run/"trials.csv",trials,fields)
    templates={}
    for condition in ("original","no_vq","vq48"):
        for sid in sorted(set(r["speaker_id"] for r in rows)):
            keys=[f"{condition}__{r['utterance_id']}" for r in rows if r["speaker_id"]==sid and r["role"]=="enroll"]
            if all(k in embeddings for k in keys):
                templates[(condition,sid)]=enroll([embeddings[k] for k in keys])
    scores=[]
    for t in trials:
        template=templates.get((t["enroll_condition"],t["enroll_speaker_id"]))
        probe=embeddings.get(f"{t['test_condition']}__{t['test_utterance_id']}")
        if template is None or probe is None:
            failures.append({"component":"trial","protocol":t["protocol"],"enroll_speaker_id":t["enroll_speaker_id"],
                             "test_utterance_id":t["test_utterance_id"],"error":"embedding_unavailable"})
        else:
            scores.append({**t,"score":float(np.dot(template,probe))})
    write_csv(run/"scores.csv",scores,fields+["score"])
    write_json(run/"failure_report.json",failures)
    counts["total_seconds"]=time.perf_counter()-started
    write_json(run/"execution_counts.json",counts)
    metrics=recompute(run)
    plot_summary(run,metrics,scores)
    write_json(run/"progress.json",{"stage":"finished","status":metrics["status"]})
    return run,metrics

def plot_summary(run,metrics,scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    w=[(k,v["wer"]) for k,v in metrics["wer"].items() if v["wer"] is not None]
    e=[(k,v["sex_macro_eer"]) for k,v in metrics["eer"].items() if v["sex_macro_eer"] is not None]
    for ax,values,label in ((axes[0],w,"WER"),(axes[1],e,"EER (sex macro)")):
        ax.bar([k for k,v in values],[100*v for k,v in values])
        ax.set_ylabel(label+" (%)")
        ax.tick_params(axis="x",rotation=30)
        if not values:
            ax.text(.5,.5,"No valid metric",ha="center",transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(run/"metrics.png",dpi=120); plt.close(fig)
    fig,axes=plt.subplots(5,2,figsize=(10,14))
    for i,(protocol,_,_) in enumerate(PROTOCOLS):
        for j,sex in enumerate(("M","F")):
            ax=axes[i,j]
            for label in (0,1):
                values=[s["score"] for s in scores if s["protocol"]==protocol and s["sex"]==sex and s["label"]==label]
                if values:
                    ax.hist(values,bins=np.linspace(-1,1,41),alpha=.5,label="same source" if label else "different source")
            ax.set_title(protocol+" "+sex)
            ax.set_xlim(-1,1)
            if ax.has_data(): ax.legend()
    fig.tight_layout(); fig.savefig(run/"score_distributions.png",dpi=120); plt.close(fig)

