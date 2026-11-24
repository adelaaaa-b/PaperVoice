"""40-speaker extension: preserve old samples, freeze new ones, reuse verified evidence."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
from types import SimpleNamespace
import zipfile
import numpy as np
import soundfile as sf
import yaml
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from speaker_anon.config import load_config,digest,write_json
from speaker_anon.dataset import FIELDS,read_manifest,write_csv,validate_manifest
from speaker_anon.pipeline import Engine
from speaker_anon.audio import preprocess
from speaker_anon import benchmark
from speaker_anon.metrics import enroll,wer,corpus_wer,eer
from speaker_anon.evidence import validate_coverage,TRIAL_FIELDS
from run_f0_experiment import execute as run_f0,CONDITION,CONDITIONS,ALL_PROTOCOLS
OUT=ROOT/'outputs/benchmarks/main40_20261029'
OLD=ROOT/'outputs/benchmarks/test_mini'
OLD_F0=ROOT/'outputs/benchmarks/f0_snr15_20261029'
SEEDS=[2026,2027,2028]

def inventory(folder):
    return {str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}

def jsonl(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def select_new(c,old):
    """All remaining test-clean speakers; stable per-speaker RNG independent of outcomes."""
    base=Path(c['data_dir'])/'LibriSpeech';sexes={}
    for line in (base/'SPEAKERS.TXT').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith(';'):
            a=[s.strip() for s in line.split('|')]
            if len(a)>=3 and a[2]=='test-clean':sexes[a[0]]=a[1]
    old_ids={r['speaker_id'] for r in old};new=[]
    for sid in sorted(set(sexes)-old_ids):
        items=[]
        for p in sorted((base/'test-clean'/sid).glob('*/*.trans.txt')):
            for line in p.read_text().splitlines():
                uid,text=line.split(' ',1);wav=p.parent/(uid+'.flac');seconds=sf.info(wav).duration
                if c['min_seconds']<=seconds<=c['max_seconds']:
                    items.append(dict(utterance_id=uid,speaker_id=sid,sex=sexes[sid],chapter=uid.split('-')[1],split='test-clean',path=str(wav.relative_to(ROOT)),seconds=seconds,reference_text=text))
        assert len(items)>=10
        items.sort(key=lambda r:r['utterance_id']);rng=random.Random('n015-main40-2026:'+sid)
        chapters=sorted({r['chapter'] for r in items})
        valid=[ch for ch in chapters if sum(r['chapter']==ch for r in items)>=7 and sum(r['chapter']!=ch for r in items)>=3]
        if valid:
            ch=rng.choice(valid);test=rng.sample([r for r in items if r['chapter']==ch],7);reg=rng.sample([r for r in items if r['chapter']!=ch],3)
            rule='enroll_and_test_chapters_disjoint'
        else:
            picked=rng.sample(items,10);reg,test=picked[:3],picked[3:];rule='relaxed_chapter_overlap_utterances_disjoint'
        for role,group in [('enroll',reg),('test',test)]:
            for r in group:new.append({**r,'role':role,'chapter_rule':rule,'input_sha256':digest(ROOT/r['path'])})
    assert Counter({r['speaker_id']:r['sex'] for r in new}.values())=={'M':10,'F':10}
    return sorted(new,key=lambda r:(r['speaker_id'],r['role'],r['utterance_id']))

def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    c=load_config();old=read_manifest(OLD/'manifest.csv');new=select_new(c,old)
    rows=sorted(old+new,key=lambda r:(r['speaker_id'],r['role'],r['utterance_id']))
    validate_manifest(rows,c);assert len(rows)==400
    write_csv(OUT/'manifest.csv',rows,FIELDS);write_csv(OUT/'new20_manifest.csv',new,FIELDS)
    write_json(OUT/'old_artifact_inventory.json',{'baseline':inventory(OLD),'f0':inventory(OLD_F0)})
    prior=json.loads((ROOT/'configs/f0_experiment.json').read_text())
    plan={**prior,'question':'Four-condition fixed-evaluator course reproduction on 40 speakers',
          'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'date':'2026-10-29',
          'baseline':str(OLD.relative_to(ROOT)),'manifest_sha256':digest(OUT/'manifest.csv'),
          'new20_manifest_sha256':digest(OUT/'new20_manifest.csv'),
          'speakers':40,'sex_counts':{'M':20,'F':20},'utterances':400,'enrollment':120,'test':280,
          'sample_selection':'Preserve old 20 verbatim; all remaining 20 test-clean speakers; per-speaker Random(n015-main40-2026:<id>), 3-20 seconds, prefer disjoint chapters.',
          'seeds':SEEDS,'main_seed':None,'sensitivity_seeds':[],
          'primary_f0_summary':'Arithmetic mean of three independently computed seed metrics, not pooled trials.',
          'primary_comparison':'three-seed mean F0 minus VQ48: WER, OA EER, AA EER',
          'secondary_comparisons':['no_vq minus original','vq48 minus no_vq','each F0 seed minus vq48'],
          'uncertainty':'2000 paired sex-stratified probe-speaker bootstrap replicates, seed 104729; same speaker weights for every condition and seed; percentile 95% CI; fixed enrollment and three realized noise seeds.',
          'reporting':['all 40','M and F','old20 and newly added20 separately; all40 not independent confirmation'],
          'reused_evidence':'All old20 conditions and three F0 seeds, conditional on hashes, provenance and replay controls; recompute ALL40 trials including old-new impostors.',
          'historical_results_known':True,'confirmatory_significance_claim':False,'stop_rule':'Complete fixed 40; no optional expansion based on significance.',
          'compute_scope':'New inference only for new20; no training, cloud, frontend or bonus experiments.',
          'hard_timeout_seconds':10800}
    write_json(OUT/'frozen_plan.json',plan)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for folder in ('src','scripts','tests','configs'):
            for p in sorted((ROOT/folder).rglob('*')):
                if p.is_file() and p.suffix in ('.py','.json','.yaml','.txt') and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT))
    write_json(OUT/'progress.json',{'stage':'prepared','speakers':40,'new_speakers':20})
    print(json.dumps({'prepared':str(OUT),'manifest_sha256':digest(OUT/'manifest.csv'),'new20_sha256':digest(OUT/'new20_manifest.csv')}),flush=True)

def check_reuse(c):
    frozen=json.loads((OUT/'old_artifact_inventory.json').read_text())
    assert frozen=={'baseline':inventory(OLD),'f0':inventory(OLD_F0)},'old_artifacts_changed'
    # Only runner/reporting code may change; inference and evaluator adapters must match prior run snapshot.
    names=['anonymizer','audio','asr_client','asv','pipeline','metrics','f0_noise']
    with zipfile.ZipFile(OLD_F0/'source_snapshot.zip') as z:
        for name in names:
            p='src/speaker_anon/'+name+'.py';assert z.read(p)==(ROOT/p).read_bytes(),p
    eng=Engine(c);previous=json.loads((OLD/'provenance.json').read_text())
    for key in ('source_commit','resources','asr_evaluator','packages','upstream_python_sha256','device'):
        assert eng.prov[key]==previous[key],f'provenance_changed:{key}'
    prior_config=yaml.safe_load((OLD/'run_config.yaml').read_text())
    for key in ('target_speaker','sample_rate','batch_size','device','asr_device','f0_transformation','normalization_version','output_subtype','silence_rms','seed'):
        assert c[key]==prior_config[key],key
    row=next(r for r in read_manifest(OLD/'manifest.csv') if r['role']=='test');uid=row['utterance_id']
    x,_=preprocess(ROOT/row['path'],c);oldx,_=sf.read(OLD/f'audio/original/{uid}.wav',dtype='float32')
    assert np.array_equal(x.reshape(-1),oldx)
    with eng.guard():
        for v in ('vq48','no_vq'):
            y,_,_=eng.anon.convert(x,v);saved,_=sf.read(OLD/f'audio/{v}/{uid}.wav',dtype='float32')
            assert np.array_equal(y,saved),f'waveform_changed:{v}'
        value,embedding=eng.evaluate_saved(OLD/f'audio/original/{uid}.wav',row['reference_text'])
    ref=next(r for r in jsonl(OLD/'asr_results.jsonl') if r['condition']=='original' and r['utterance_id']==uid)
    assert not value['errors'] and value['transcript']==ref['transcript']
    with np.load(OLD/'embeddings.npz') as emb:assert np.allclose(embedding,emb['original__'+uid],atol=1e-7,rtol=0)
    write_json(OUT/'reuse_verification.json',{'passed':True,'uid':uid,'waveforms_exact':['original','vq48','no_vq'],'asr_transcript_exact':True,'asv_absolute_tolerance':1e-7,'extra_control_anonymizations':2,'extra_control_asr':1,'extra_control_asv':1,'inference_source_unchanged':names,'provenance_matched':True})
    write_json(OUT/'provenance.json',eng.prov)
    del eng;gc.collect()

def merged_seed(seed):
    run=OUT/f'seed_{seed}';run.mkdir(exist_ok=False)
    sources=[OLD_F0/f'seed_{seed}',OUT/f'new20_f0/seed_{seed}']
    rows=read_manifest(OUT/'manifest.csv');records=[];embeddings={};audio=[]
    for src in sources:
        records.extend(jsonl(src/'asr_results.jsonl'))
        with np.load(src/'embeddings.npz') as data:
            for key in data.files:
                assert key not in embeddings;embeddings[key]=data[key]
        for r in read_manifest(src/'audio_manifest.csv'):
            p=src/r['path'];assert digest(p)==r['sha256']
            dest=run/'audio'/CONDITION/p.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
            audio.append({**r,'path':str(dest.relative_to(run))})
        for p in (src/'traces').glob('*.json'):
            dest=run/'traces'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
    shutil.copyfile(OUT/'manifest.csv',run/'manifest.csv')
    (run/'asr_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    np.savez(run/'embeddings.npz',**embeddings)
    write_csv(run/'audio_manifest.csv',audio,['utterance_id','path','sha256','samples'])
    templates={(c,sid):enroll([embeddings[f"{c}__{r['utterance_id']}"] for r in rows if r['role']=='enroll' and r['speaker_id']==sid]) for c in CONDITIONS for sid in {r['speaker_id'] for r in rows}}
    trials=[]
    for protocol,reg,probe in ALL_PROTOCOLS:
        for r in rows:
            if r['role']!='test':continue
            for sid in sorted({r2['speaker_id'] for r2 in rows if r2['sex']==r['sex']}):
                trials.append(dict(protocol=protocol,enroll_condition=reg,test_condition=probe,sex=r['sex'],enroll_speaker_id=sid,test_utterance_id=r['utterance_id'],test_speaker_id=r['speaker_id'],label=int(sid==r['speaker_id'])))
    scores=[{**t,'score':float(templates[t['enroll_condition'],t['enroll_speaker_id']]@embeddings[t['test_condition']+'__'+t['test_utterance_id']])} for t in trials]
    write_csv(run/'trials.csv',trials,TRIAL_FIELDS);write_csv(run/'scores.csv',scores,[*TRIAL_FIELDS,'score'])
    validate_coverage(rows,records,scores,trials,CONDITIONS,ALL_PROTOCOLS)
    assert len(records)==1120 and len(embeddings)==1600 and len(scores)==39200
    source={r['utterance_id']:r for r in rows}
    for r in records:
        assert r['speaker_id']==source[r['utterance_id']]['speaker_id']
        assert r['reference_text']==source[r['utterance_id']]['reference_text']
        rec=wer(r['reference_text'],r['transcript']);assert rec['wer_counts']==r['wer_counts'] and rec['wer']==r['wer']
    assert all(np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-5 for v in embeddings.values())
    metrics={'wer':{c:corpus_wer([r for r in records if r['condition']==c]) for c in CONDITIONS},'eer':{}}
    for p,_,_ in ALL_PROTOCOLS:
        m={s:eer([r['score'] for r in scores if r['protocol']==p and r['sex']==s],[r['label'] for r in scores if r['protocol']==p and r['sex']==s]) for s in ('M','F')}
        m['sex_macro_eer']=float(np.mean([m[s]['eer'] for s in ('M','F')]))
        assert all(m[s]['positive']==140 and m[s]['negative']==2660 for s in ('M','F'))
        metrics['eer'][p]=m
    write_json(run/'metrics.json',metrics)
    write_json(run/'verification.json',{'passed':True,'speakers':40,'asr_recounted':1120,'embeddings':1600,'scores_rebuilt':39200,'all_old_new_impostor_trials_included':True,'f0_audio':400,'sources':[str(s.relative_to(ROOT)) for s in sources]})
    return metrics

def execute():
    started=time.time();c=load_config();c['cache']=False
    plan=json.loads((OUT/'frozen_plan.json').read_text())
    assert digest(OUT/'manifest.csv')==plan['manifest_sha256'] and digest(OUT/'new20_manifest.csv')==plan['new20_manifest_sha256']
    validate_manifest(read_manifest(OUT/'manifest.csv'),c)
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('main40_timeout')));signal.alarm(10800)
    write_json(OUT/'process.json',{'pid':os.getpid(),'started_utc':datetime.now(timezone.utc).isoformat(),'hard_timeout_seconds':10800})
    try:
        write_json(OUT/'progress.json',{'stage':'reuse_controls'})
        check_reuse(c)
        write_json(OUT/'progress.json',{'stage':'new20_baseline'})
        # Existing 20-person evaluator is intentionally used only for the NEW20 block.
        _,m=benchmark.evaluate(c,OUT/'new20_manifest.csv',OUT/'new20_baseline')
        assert m['G2_PASS'] and m['failures']==0
        gc.collect()
        write_json(OUT/'progress.json',{'stage':'new20_f0'})
        run_f0(SimpleNamespace(base=str(OUT/'new20_baseline'),out=str(OUT/'new20_f0'),seeds=SEEDS,plan=str(OUT/'frozen_plan.json')))
        signal.alarm(max(1,int(10800-(time.time()-started))))
        write_json(OUT/'progress.json',{'stage':'merge_and_verify'})
        for seed in SEEDS:merged_seed(seed)
        frozen=json.loads((OUT/'old_artifact_inventory.json').read_text())
        assert frozen=={'baseline':inventory(OLD),'f0':inventory(OLD_F0)}
        write_json(OUT/'progress.json',{'stage':'inference_complete','elapsed_seconds':time.time()-started,'old_artifacts_unchanged':True})
    except Exception as e:
        write_json(OUT/'failure.json',{'error':str(e),'elapsed_seconds':time.time()-started});raise
    finally:signal.alarm(0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    elif a.run:execute()
    else:p.error('choose --prepare or --run')
