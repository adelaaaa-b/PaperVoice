"""Frozen fourth-condition extension. Never overwrite the original experiment."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import zipfile
import numpy as np
import soundfile as sf
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from speaker_anon.config import load_config,digest,write_json
from speaker_anon.dataset import read_manifest,validate_manifest,write_csv
from speaker_anon.pipeline import Engine
from speaker_anon.f0_noise import F0GaussianNoise,ALGORITHM
from speaker_anon.audio import save_audio
from speaker_anon.benchmark import PROTOCOLS,build_trials
from speaker_anon.metrics import corpus_wer,eer,enroll,wer
from speaker_anon.evidence import validate_coverage,TRIAL_FIELDS

CONDITION="vq48_f0_snr15"
CONDITIONS=("original","no_vq","vq48",CONDITION)
ALL_PROTOCOLS=PROTOCOLS+[("OA_"+CONDITION,"original",CONDITION),("AA_"+CONDITION,CONDITION,CONDITION)]

def summarize(run):
    manifest=read_manifest(run/"manifest.csv")
    records=[json.loads(x) for x in (run/"asr_results.jsonl").read_text().splitlines()]
    scores=read_manifest(run/"scores.csv")
    trials=read_manifest(run/"trials.csv")
    validate_coverage(manifest,records,scores,trials,CONDITIONS,ALL_PROTOCOLS)
    embeddings=np.load(run/"embeddings.npz",allow_pickle=False)
    expected_keys={f"{c}__{r['utterance_id']}" for c in CONDITIONS for r in manifest}
    assert set(embeddings.files)==expected_keys
    assert all(np.isfinite(embeddings[k]).all() and abs(np.linalg.norm(embeddings[k])-1)<1e-5 for k in embeddings.files)
    source={r["utterance_id"]:r for r in manifest}
    for r in records:
        assert r["reference_text"]==source[r["utterance_id"]]["reference_text"]
        computed=wer(r["reference_text"],r["transcript"])
        assert computed["wer_counts"]==r["wer_counts"] and computed["wer"]==r["wer"]
    templates={}
    for c in CONDITIONS:
        for sid in {r["speaker_id"] for r in manifest}:
            values=[embeddings[f"{c}__{r['utterance_id']}"] for r in manifest if r["speaker_id"]==sid and r["role"]=="enroll"]
            mean=np.mean([v/np.linalg.norm(v) for v in values],axis=0)
            templates[(c,sid)]=mean/np.linalg.norm(mean)
    max_error=0.
    for s in scores:
        value=float(templates[(s["enroll_condition"],s["enroll_speaker_id"])]@embeddings[f"{s['test_condition']}__{s['test_utterance_id']}"])
        max_error=max(max_error,abs(value-float(s["score"])))
    assert max_error<1e-6
    result={"schema_version":"four_condition_v1","condition":CONDITION,"wer":{},"eer":{},"complete":True}
    for c in CONDITIONS:
        result["wer"][c]=corpus_wer([r for r in records if r["condition"]==c])
    for protocol,_,_ in ALL_PROTOCOLS:
        values={}
        for sex in ("M","F"):
            group=[r for r in scores if r["protocol"]==protocol and r["sex"]==sex]
            values[sex]=eer([float(r["score"]) for r in group],[int(r["label"]) for r in group])
        values["sex_macro_eer"]=float(np.mean([values[s]["eer"] for s in ("M","F")]))
        result["eer"][protocol]=values
    traces=[json.loads(p.read_text())["trace"]["f0_perturbation"] for p in sorted((run/"traces").glob("*.json"))]
    assert len(traces)==len(manifest) and all(t["unvoiced_unchanged"] for t in traces)
    assert all(t["algorithm"]==ALGORITHM and t["target_snr_db"]==15 and t["enabled"] for t in traces)
    measured=[]
    for t in traces:
        clean=np.array(t["normalized_f0"]);noisy=np.array(t["noisy_normalized_f0"]);mask=np.array(t["voiced_mask"],dtype=bool)
        assert np.array_equal(clean[~mask],noisy[~mask])
        assert np.isfinite(noisy).all()
        if t["observed_snr_db"] is not None:
            observed=10*np.log10(np.mean(clean[mask]**2)/np.mean((noisy[mask]-clean[mask])**2))
            assert abs(observed-t["observed_snr_db"])<1e-5
            measured.append(observed)
    result["f0_noise"]={"algorithm":ALGORITHM,"target_snr_db":15,"observed_snr_db_mean":float(np.mean(measured)),
        "observed_snr_db_min":float(np.min(measured)),"observed_snr_db_max":float(np.max(measured)),
        "degenerate_count":sum(t["degenerate"] for t in traces),"unvoiced_unchanged":True}
    counts=json.loads((run/"execution_counts.json").read_text())
    assert counts["new_anonymization"]==200 and counts["new_asr"]==140 and counts["new_asv"]==200
    assert not json.loads((run/"failure_report.json").read_text())
    # Check saved output bytes as well as metric intermediates.
    saved=read_manifest(run/"audio_manifest.csv")
    assert {r["utterance_id"] for r in saved}==set(source) and len(saved)==200
    for row in saved:
        p=run/row["path"]
        assert digest(p)==row["sha256"]
        x,sr=sf.read(p,dtype="float32")
        assert sr==16000 and x.ndim==1 and len(x)==int(row["samples"]) and np.isfinite(x).all()
    result["execution_counts"]=counts
    write_json(run/"verification.json",{"passed":True,"asr_recounted":len(records),"embeddings":len(embeddings.files),
        "scores_recomputed":len(scores),"unique_complete_trials":True,"maximum_score_error":max_error,
        "audio_verified":len(saved),"f0_traces_verified":len(traces)})
    write_json(run/"metrics.json",result)
    return result

def execute(args):
    base=ROOT/args.base
    out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=False)
    started=time.time()
    write_json(out/"process.json",{"pid":os.getpid(),"started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"hard_timeout_seconds":7200})
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError("experiment_7200s_timeout")))
    signal.alarm(7200)
    c=load_config();c["cache"]=False
    rows=read_manifest(base/"manifest.csv");validate_manifest(rows,c)
    engine=Engine(c)
    old_prov=json.loads((base/"provenance.json").read_text())
    assert engine.prov["resources"]==old_prov["resources"],"resource_change"
    assert engine.prov["asr_evaluator"]==old_prov["asr_evaluator"],"evaluator_change"
    assert engine.prov["packages"]==old_prov["packages"],"package_change"
    assert engine.prov["upstream_python_sha256"]==old_prov["upstream_python_sha256"],"upstream_change"
    old_config=yaml.safe_load((base/"run_config.yaml").read_text())
    for key in ("device","asr_device","sample_rate","batch_size","target_speaker","f0_transformation","normalization_version","output_subtype"):
        assert c[key]==old_config[key],f"changed_control:{key}"
    baseline_files={str(p.relative_to(base)):digest(p) for p in sorted(base.rglob('*')) if p.is_file()}
    write_json(out/"baseline_inventory.json",baseline_files)
    write_json(out/"provenance.json",engine.prov)
    shutil.copyfile(ROOT/getattr(args,"plan","configs/f0_experiment.json"),out/"frozen_plan.json")
    with zipfile.ZipFile(out/"source_snapshot.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for folder in ("src","scripts","tests","configs"):
            for p in sorted((ROOT/folder).rglob('*')):
                if p.is_file() and p.suffix in (".py",".json",".yaml",".txt") and "__pycache__" not in p.parts:z.write(p,p.relative_to(ROOT))
    original_asr=[json.loads(x) for x in (base/"asr_results.jsonl").read_text().splitlines()]
    original_embeddings=np.load(base/"embeddings.npz",allow_pickle=False)
    base_scores=read_manifest(base/"scores.csv")
    validate_coverage(rows,original_asr,base_scores,read_manifest(base/"trials.csv"),CONDITIONS[:3],PROTOCOLS)
    with engine.guard():
        # Exact no-op control on an existing test utterance before stochastic runs.
        row=next(r for r in rows if r["role"]=="test")
        x,_=sf.read(base/"audio/original"/(row["utterance_id"]+".wav"),dtype="float32")
        plain,_,_=engine.anon.convert(x[None,:],"vq48")
        control,_,_=engine.anon.convert(x[None,:],"vq48",F0GaussianNoise(2026,row["utterance_id"],enabled=False))
        archived,_=sf.read(base/"audio/vq48"/(row["utterance_id"]+".wav"),dtype="float32")
        assert np.array_equal(plain,control) and np.array_equal(plain,archived),"baseline_noop_mismatch"
        probe=F0GaussianNoise(2026,row["utterance_id"])
        a,_,_=engine.anon.convert(x[None,:],"vq48",probe)
        b,_,_=engine.anon.convert(x[None,:],"vq48",F0GaussianNoise(2026,row["utterance_id"]))
        assert np.array_equal(a,b) and not np.array_equal(a,plain),"stochastic_replay_failed"
        write_json(out/"control_verification.json",{"utterance_id":row["utterance_id"],"baseline_waveform_exact":True,
            "disabled_noise_waveform_exact":True,"same_seed_waveform_exact":True,"noise_changes_waveform":True,
            "extra_control_conversions":4})
        for seed in args.seeds:
            run=out/f"seed_{seed}";run.mkdir()
            (run/"audio"/CONDITION).mkdir(parents=True)
            (run/"traces").mkdir()
            shutil.copyfile(base/"manifest.csv",run/"manifest.csv")
            cfg={**c,"experiment_condition":CONDITION,"noise_seed":seed,"f0_algorithm":ALGORITHM,"snr_db":15,"baseline_source":str(base)}
            (run/"run_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=True))
            counts={"new_anonymization":0,"new_asr":0,"new_asv":0,"cache_hits":0,"imported_asr":420,"imported_embeddings":600,"imported_scores":7000}
            failures=[];records=list(original_asr);embeddings={k:original_embeddings[k] for k in original_embeddings.files};audio_rows=[]
            run_started=time.perf_counter()
            write_json(run/"failure_report.json",failures)
            try:
                for i,row in enumerate(rows):
                    uid=row["utterance_id"]
                    write_json(out/"progress.json",{"seed":seed,"stage":"anonymize","completed":i,"total":len(rows),"utterance_id":uid,"elapsed_seconds":time.time()-started})
                    x,_=sf.read(base/"audio/original"/(uid+".wav"),dtype="float32")
                    y,trace,timing=engine.anon.convert(x[None,:],"vq48",F0GaussianNoise(seed,uid))
                    dest=run/"audio"/CONDITION/(uid+".wav")
                    save_audio(dest,y,c)
                    write_json(run/"traces"/(uid+".json"),{"trace":trace,"timings":timing})
                    audio_rows.append({"utterance_id":uid,"path":str(dest.relative_to(run)),"sha256":digest(dest),"samples":len(y)})
                    counts["new_anonymization"]+=1
                    write_json(run/"execution_counts.json",counts)
                with (run/"new_asr_results.jsonl").open("w") as log:
                    for i,row in enumerate(rows):
                        uid=row["utterance_id"]
                        write_json(out/"progress.json",{"seed":seed,"stage":"evaluate","completed":i,"total":len(rows),"utterance_id":uid,"elapsed_seconds":time.time()-started})
                        value,embedding=engine.evaluate_saved(run/"audio"/CONDITION/(uid+".wav"),row["reference_text"],do_asr=row["role"]=="test")
                        if value["errors"] or embedding is None:raise RuntimeError(f"evaluation_failed:{uid}:{value['errors']}")
                        embeddings[f"{CONDITION}__{uid}"]=embedding;counts["new_asv"]+=1
                        if row["role"]=="test":
                            item={"utterance_id":uid,"speaker_id":row["speaker_id"],"condition":CONDITION,"reference_text":row["reference_text"],**value}
                            records.append(item);log.write(json.dumps(item)+"\n");log.flush();counts["new_asr"]+=1
                        write_json(run/"execution_counts.json",counts)
                templates={}
                for reg in ("original",CONDITION):
                    for sid in {r["speaker_id"] for r in rows}:
                        templates[(reg,sid)]=enroll([embeddings[f"{reg}__{r['utterance_id']}"] for r in rows if r["speaker_id"]==sid and r["role"]=="enroll"])
                extra=[]
                for t in build_trials(rows):
                    if t["protocol"] not in ("OA_vq48","AA_vq48"):continue
                    t={k:v.replace("vq48",CONDITION) if k in ("protocol","enroll_condition","test_condition") else v for k,v in t.items()}
                    extra.append({**t,"score":float(templates[(t["enroll_condition"],t["enroll_speaker_id"])]@embeddings[f"{CONDITION}__{t['test_utterance_id']}"])})
                scores=base_scores+extra
                write_csv(run/"scores.csv",scores,[*TRIAL_FIELDS,"score"])
                write_csv(run/"trials.csv",[{k:r[k] for k in TRIAL_FIELDS} for r in scores],TRIAL_FIELDS)
                write_csv(run/"audio_manifest.csv",audio_rows,["utterance_id","path","sha256","samples"])
                (run/"asr_results.jsonl").write_text(''.join(json.dumps(r)+"\n" for r in records))
                np.savez(run/"embeddings.npz",**embeddings)
                counts["total_seconds"]=time.perf_counter()-run_started
                write_json(run/"execution_counts.json",counts)
                result=summarize(run)
                print(json.dumps({"seed":seed,"wer":result["wer"][CONDITION]["wer"],"oa":result["eer"]["OA_"+CONDITION]["sex_macro_eer"],"aa":result["eer"]["AA_"+CONDITION]["sex_macro_eer"]}),flush=True)
            except Exception as exc:
                failures.append({"error":str(exc),"counts":counts})
                write_json(run/"failure_report.json",failures)
                write_json(out/"progress.json",{"stage":"failed","seed":seed,"error":str(exc)})
                raise
    assert baseline_files=={str(p.relative_to(base)):digest(p) for p in sorted(base.rglob('*')) if p.is_file()},"baseline_modified"
    write_json(out/"progress.json",{"stage":"complete","seeds":args.seeds,"elapsed_seconds":time.time()-started,"baseline_unchanged":True})
    signal.alarm(0)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--base",default="outputs/benchmarks/test_mini")
    p.add_argument("--out",default="outputs/benchmarks/f0_snr15_20261029")
    p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028])
    p.add_argument("--plan",default="configs/f0_experiment.json")
    p.add_argument("--verify",type=Path)
    a=p.parse_args()
    if a.verify:print(json.dumps(summarize(a.verify),indent=2))
    else:execute(a)
