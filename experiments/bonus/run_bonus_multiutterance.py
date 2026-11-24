"""Frozen, restartable course bonus experiment. Never writes main40 artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import csv
from pathlib import Path
import sys
import time
import traceback
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import digest, write_json, load_config
from speaker_anon.metrics import eer
from speaker_anon.bonus_statistics import unit, pooled, attack_scores, bootstrap_eer, top1_by_speaker, bootstrap_weights

MAIN = ROOT / 'outputs/benchmarks/main40_20261029'
OLD = ROOT / 'outputs/benchmarks/test_mini'
OUT = ROOT / 'outputs/benchmarks/bonus_multiutterance_20261103'
PLAN = ROOT / 'configs/bonus_multiutterance_v1.json'
CONDITIONS = ['original', 'no_vq', 'vq48', 'f0_2026', 'f0_2027', 'f0_2028']
ATTACKS = ['OA', 'AA', 'OA_centered', 'AA_centered']
KS = [1, 3, 5]


def now():
    return datetime.now(timezone.utc).isoformat()


def event(phase, **data):
    record = {'time': now(), 'phase': phase, **data}
    print(json.dumps(record, ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def rows(path):
    return list(csv.DictReader(path.open()))


def csvwrite(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def code_inventory():
    files = [PLAN, Path(__file__), ROOT / 'src/speaker_anon/bonus_statistics.py', ROOT / 'tests/test_bonus_statistics.py']
    # Include imported metric/config implementation in the freeze too.
    files += [ROOT / f'src/speaker_anon/{x}.py' for x in ['metrics','uncertainty','config','asv']]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def protected_inventory():
    files = []
    for folder in [MAIN, OLD, ROOT / 'outputs/benchmarks/f0_snr15_20261029', ROOT / 'src/speaker_anon', ROOT / 'configs']:
        files += [p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p != PLAN and p.name != 'bonus_statistics.py']
    files += [ROOT / 'reports/MAIN40_EXPERIMENT_REPORT.md']
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))}


def load_data():
    manifest = rows(MAIN / 'manifest.csv')
    ids = [r['utterance_id'] for r in manifest]
    assert len(manifest) == len(set(ids)) == 400
    sexmap = {r['speaker_id']: r['sex'] for r in manifest}
    groups = {s: sorted(k for k,v in sexmap.items() if v == s) for s in ['F','M']}
    assert all(len(v) == 20 for v in groups.values())
    by = {(sid,role): sorted([r for r in manifest if r['speaker_id']==sid and r['role']==role],key=lambda r:r['utterance_id']) for sid in sexmap for role in ['enroll','test']}
    assert all(len(by[s,'enroll'])==3 and len(by[s,'test'])==7 for s in sexmap)
    assert min(float(r['seconds']) for r in manifest if r['role']=='test') >= 3
    data = {}
    for seed in [2026,2027,2028]:
        with np.load(MAIN / f'seed_{seed}/embeddings.npz', allow_pickle=False) as z:
            assert len(z.files) == 1600
            for c in ['original','no_vq','vq48','vq48_f0_snr15']:
                key = f'f0_{seed}' if c == 'vq48_f0_snr15' else c
                values = {uid: z[f'{c}__{uid}'].astype(float) for uid in ids}
                assert all(v.shape==(256,) and np.isfinite(v).all() and abs(np.linalg.norm(v)-1)<1e-5 for v in values.values())
                if key in data:
                    assert all(np.array_equal(v,data[key][uid]) for uid,v in values.items())
                else:
                    data[key] = values
    return manifest, groups, by, data


def freeze():
    if (OUT/'frozen.json').exists():
        check_freeze(); event('freeze_already_exists'); return
    # No scoring before the freeze; metadata and availability checks only.
    manifest, groups, by, data = load_data()
    protected = protected_inventory()
    write_json(OUT/'protected_before.json', protected)
    p = json.loads(PLAN.read_text())
    frozen = {'frozen_at_utc': now(), 'plan': p, 'code_sha256': code_inventory(),
              'protected_inventory_sha256': digest(OUT/'protected_before.json'),
              'manifest_sha256': digest(MAIN/'manifest.csv'), 'protected_files':len(protected),
              'metadata': {'speakers':40,'enrollment':120,'test':280,'chapter_rules':dict(Counter(r['chapter_rule'] for r in manifest)),
                           'minimum_test_seconds':min(float(r['seconds']) for r in manifest if r['role']=='test')}}
    write_json(OUT/'frozen.json',frozen)
    with zipfile.ZipFile(OUT/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in frozen['code_sha256']:z.write(ROOT/path,path)
    event('frozen',protected_files=len(protected),protocol_sha256=digest(OUT/'frozen.json'))


def check_freeze():
    f=json.loads((OUT/'frozen.json').read_text())
    assert f['code_sha256']==code_inventory(), 'analysis code changed after freeze'
    assert f['manifest_sha256']==digest(MAIN/'manifest.csv')
    assert f['protected_inventory_sha256']==digest(OUT/'protected_before.json')
    return f


def make_galleries(groups, by, data):
    return {(c,sex):unit(np.array([unit([data[c][r['utterance_id']] for r in by[s,'enroll']]).mean(0) for s in sids])) for c in CONDITIONS for sex,sids in groups.items()}


def score_archive():
    check_freeze()
    manifest,groups,by,data=load_data();galleries=make_galleries(groups,by,data)
    scores={};design=[];diagnostics=[]
    for c in CONDITIONS:
        for sex,sids in groups.items():
            x=np.array([unit([data[c][r['utterance_id']] for r in by[s,'test']]) for s in sids])
            for k in KS:
                p = np.array([pooled(v,k)[0] for v in x]);ids=pooled(x[0],k)[1]
                for a in ATTACKS:
                    scores[f'{c}/{a}/{k}/{sex}']=np.array([attack_scores(v,galleries['original',sex],galleries[c,sex],a) for v in p])
                if c=='original':
                    for i,sid in enumerate(sids):
                        for q,idx in enumerate(ids):
                            rr=[by[sid,'test'][j] for j in idx]
                            design.append({'sex':sex,'speaker_id':sid,'k':k,'subset_id':q,'utterance_ids':'|'.join(r['utterance_id'] for r in rr),'total_seconds':sum(float(r['seconds']) for r in rr)})
            own=np.einsum('sqd,sd->sq',x,galleries[c,sex])
            all_scores=x@galleries[c,sex].T
            other=all_scores[~np.broadcast_to(np.eye(20,dtype=bool)[:,None,:],all_scores.shape)]
            dup_error=max(np.max(abs(unit(np.repeat(x[:,:,None,:],k,axis=2).mean(2))-x)) for k in KS)
            assert dup_error<1e-12
            diagnostics.append({'condition':c,'sex':sex,'within_source_gallery_cosine':float(own.mean()),'between_source_gallery_cosine':float(other.mean()),
                                'cosine_gap':float(own.mean()-other.mean()),'gallery_mean_norm':float(np.linalg.norm(galleries[c,sex].mean(0))),
                                'duplicate_pooling_max_abs_error':float(dup_error)})
    np.savez_compressed(OUT/'scores.npz',**scores)
    csvwrite(OUT/'subset_design.csv',design);csvwrite(OUT/'mechanism.csv',diagnostics)
    event('scores_completed',score_arrays=len(scores),queries_per_condition=len(design),pair_scores_per_condition=len(design)*20)
    return scores


def summarize(scores, output_prefix):
    check_freeze()
    plan=json.loads(PLAN.read_text());bs=plan['uncertainty'];weights=bootstrap_weights(bs['replicates'],bs['seed'])
    samples={};records=[]
    keys=sorted(set('/'.join(k.split('/')[:3]) for k in scores))
    for j,key in enumerate(keys):
        c,a,k=key.split('/')
        sexstats={}
        for sex in ['F','M']:
            s=scores[key+'/'+sex]
            result=bootstrap_eer(s,weights[sex])
            labels=np.broadcast_to(np.eye(20)[:,None,:],s.shape).ravel()
            assert abs(result[0]-eer(s.ravel(),labels)['eer'])<1e-12
            per=top1_by_speaker(s);top=weights[sex]@per/20
            samples[f'{key}/{sex}/EER']=result; samples[f'{key}/{sex}/Top1']=top
            genuine=s[np.arange(20),:,np.arange(20)]
            impostor=s.copy();impostor[np.arange(20),:,np.arange(20)]=-np.inf
            sexstats[sex]={'genuine_mean':float(genuine.mean()),'best_impostor_margin':float((genuine-impostor.max(-1)).mean())}
        for endpoint in ['EER','Top1']:
            samples[f'{key}/all/{endpoint}']=(samples[f'{key}/F/{endpoint}']+samples[f'{key}/M/{endpoint}'])/2
        for sex in ['F','M','all']:
            r={'condition':c,'attack':a,'k':int(k),'sex':sex}
            for endpoint in ['EER','Top1']:
                v=samples[f'{key}/{sex}/{endpoint}'];lo,hi=np.quantile(v[1:],[.025,.975])
                r.update({endpoint:float(v[0]),endpoint+'_lo':float(lo),endpoint+'_hi':float(hi)})
            r.update(sexstats[sex] if sex!='all' else {m:sum(sexstats[s][m] for s in ['F','M'])/2 for m in sexstats['F']})
            records.append(r)
        event('statistics_progress',set=output_prefix,done=j+1,total=len(keys))
    if any(k.startswith('f0_') for k in samples):
        for a in ATTACKS:
            for k in KS:
                for sex in ['F','M','all']:
                    r={'condition':'f0_mean','attack':a,'k':k,'sex':sex}
                    for endpoint in ['EER','Top1']:
                        v=np.mean([samples[f'f0_{seed}/{a}/{k}/{sex}/{endpoint}'] for seed in [2026,2027,2028]],axis=0)
                        samples[f'f0_mean/{a}/{k}/{sex}/{endpoint}']=v
                        lo,hi=np.quantile(v[1:],[.025,.975]);r.update({endpoint:float(v[0]),endpoint+'_lo':float(lo),endpoint+'_hi':float(hi)})
                    r.update({m:float(np.mean([x[m] for x in records if x['condition'].startswith('f0_') and x['condition']!='f0_mean' and x['attack']==a and x['k']==k and x['sex']==sex])) for m in ['genuine_mean','best_impostor_margin']})
                    records.append(r)
    contrasts=[]
    available=sorted(set('/'.join(x.split('/')[:2]) for x in samples))
    for prefix in available:
        for sex in ['F','M','all']:
            for endpoint in ['EER','Top1']:
                a,b=f'{prefix}/5/{sex}/{endpoint}',f'{prefix}/1/{sex}/{endpoint}'
                delta=samples[a]-samples[b];lo,hi=np.quantile(delta[1:],[.025,.975])
                contrasts.append({'contrast':prefix+'/k5_minus_k1','sex':sex,'endpoint':endpoint,'difference':float(delta[0]),'lo':float(lo),'hi':float(hi)})
    if output_prefix=='main':
        for a in ATTACKS:
            for left,right in [('f0_mean','vq48'),('vq48','no_vq')]:
                for sex in ['F','M','all']:
                    for endpoint in ['EER','Top1']:
                        d=samples[f'{left}/{a}/5/{sex}/{endpoint}']-samples[f'{right}/{a}/5/{sex}/{endpoint}']
                        lo,hi=np.quantile(d[1:],[.025,.975]);contrasts.append({'contrast':f'{left}_minus_{right}/{a}/k5','sex':sex,'endpoint':endpoint,'difference':float(d[0]),'lo':float(lo),'hi':float(hi)})
    csvwrite(OUT/f'{output_prefix}_metrics.csv',records);csvwrite(OUT/f'{output_prefix}_contrasts.csv',contrasts)
    np.savez_compressed(OUT/f'{output_prefix}_bootstrap.npz',**samples)
    event('statistics_completed',set=output_prefix,rows=len(records),contrasts=len(contrasts))


def source_audio(uid, c):
    if c.startswith('f0_'):
        return MAIN/f'seed_{c[-4:]}/audio/vq48_f0_snr15/{uid}.wav'
    for base in [OLD,MAIN/'new20_baseline']:
        p=base/f'audio/{c}/{uid}.wav'
        if p.is_file():return p
    raise FileNotFoundError((uid,c))


def duration_inference():
    check_freeze()
    import soundfile as sf
    import torch
    from filelock import FileLock
    from speaker_anon.asv import ASV
    torch.set_num_threads(2)
    manifest,groups,by,data=load_data();galleries=make_galleries(groups,by,data)
    folder=OUT/'duration';folder.mkdir(exist_ok=True)
    archive=folder/'embeddings.npz'
    cache=dict(np.load(archive,allow_pickle=False)) if archive.exists() else {}
    design=[];result={};count=0;t0=time.monotonic()
    asv=ASV(load_config())
    with FileLock(str(ROOT/'outputs/compute.lock'),timeout=120):
        for c in ['original','vq48']:
            for sex,sids in groups.items():
                by_k={k:[] for k in KS}
                for sid in sids:
                    seed=int.from_bytes(hashlib.sha256(f'31032026:{sid}'.encode()).digest()[:8],'little')
                    rr=[by[sid,'test'][j] for j in np.random.default_rng(seed).permutation(7)]
                    signals={r['utterance_id']:sf.read(source_audio(r['utterance_id'],c),dtype='float32') for r in rr}
                    for x,sr in signals.values():assert sr==16000 and x.ndim==1 and len(x)>=48000 and np.isfinite(x).all()
                    for k in KS:
                        probes=[]
                        for panel in range(7):
                            selected=[rr[(panel+j)%7]['utterance_id'] for j in range(k)]
                            key=f'{c}__{sid}__{k}__{panel}'
                            lengths=[48000//k]*k;lengths[-1]+=48000-sum(lengths)
                            pieces=[];starts=[]
                            for uid,length in zip(selected,lengths):
                                signal=signals[uid][0];start=(len(signal)-length)//2
                                pieces.append(signal[start:start+length]);starts.append(start)
                            x=np.concatenate(pieces);assert len(x)==48000 and np.isfinite(x).all()
                            wav=folder/'audio'/f'{key}.wav';wav.parent.mkdir(exist_ok=True)
                            if key not in cache:
                                sf.write(wav,x,16000,subtype='FLOAT');cache[key]=asv.embed(wav)
                            else:
                                y,sr=sf.read(wav,dtype='float32');assert sr==16000 and np.array_equal(y,x)
                            assert np.isfinite(cache[key]).all() and abs(np.linalg.norm(cache[key])-1)<1e-5
                            probes.append(unit(cache[key]));count+=1
                            design.append({'key':key,'condition':c,'speaker_id':sid,'sex':sex,'k':k,'panel':panel,'utterance_ids':'|'.join(selected),
                                           'start_samples':'|'.join(map(str,starts)),'length_samples':'|'.join(map(str,lengths)),'samples':48000,'sha256':digest(wav)})
                            if count%40==0:
                                tmp=archive.with_name('embeddings.tmp.npz');np.savez_compressed(tmp,**cache);tmp.replace(archive)
                                event('duration_progress',done=count,total=1680,elapsed_seconds=round(time.monotonic()-t0,1))
                        by_k[k].append(attack_scores(np.array(probes),galleries['original',sex],galleries[c,sex],'OA'))
                for k in KS:result[f'{c}/OA/{k}/{sex}']=np.array(by_k[k])
    assert count==len(cache)==1680
    np.savez_compressed(archive,**cache);np.savez_compressed(OUT/'duration_scores.npz',**result);csvwrite(folder/'design.csv',design)
    event('duration_inference_completed',count=count,seconds=time.monotonic()-t0)
    summarize(result,'duration')


def validate():
    check_freeze();manifest,groups,by,data=load_data()
    previous=json.loads((OUT/'protected_before.json').read_text())
    current=protected_inventory();assert previous==current,'protected files changed'
    design=rows(OUT/'subset_design.csv')
    assert len(design)==2520 and Counter(int(r['k']) for r in design)=={1:280,3:1400,5:840}
    for r in design:
        assert len(set(r['utterance_ids'].split('|')))==int(r['k'])
        assert set(r['utterance_ids'].split('|')).issubset({x['utterance_id'] for x in by[r['speaker_id'],'test']})
    z=np.load(OUT/'scores.npz',allow_pickle=False)
    assert len(z.files)==144
    baseline_errors=[]
    for c in CONDITIONS:
        seed=c[-4:] if c.startswith('f0_') else '2026'
        frozen_scores=rows(MAIN/f'seed_{seed}/scores.csv')
        testc='vq48_f0_snr15' if c.startswith('f0_') else c
        for a in ['OA','AA']:
            enrollc='original' if a=='OA' else testc
            lookup={(r['test_utterance_id'],r['enroll_speaker_id']):float(r['score']) for r in frozen_scores if r['enroll_condition']==enrollc and r['test_condition']==testc}
            for sex,sids in groups.items():
                s=z[f'{c}/{a}/1/{sex}']
                expected=np.array([[[lookup[r['utterance_id'],target] for target in sids] for r in by[sid,'test']] for sid in sids])
                err=float(np.max(abs(s-expected)));assert err<1e-6;baseline_errors.append(err)
    d=rows(OUT/'duration/design.csv');assert len(d)==1680
    for c in ['original','vq48']:
        for sex,sids in groups.items():
            for sid in sids:
                for k in KS:
                    sub=[r for r in d if r['condition']==c and r['speaker_id']==sid and int(r['k'])==k]
                    assert len(sub)==7 and set(Counter(uid for r in sub for uid in r['utterance_ids'].split('|')).values())=={k}
    for r in d:
        assert int(r['samples'])==48000 and digest(OUT/'duration/audio'/f"{r['key']}.wav")==r['sha256']
    report={'passed':True,'checked_at':now(),'speakers':40,'subsets_per_condition':2520,'pair_scores_per_condition_per_attack':50400,
            'main_score_arrays':144,'duration_new_asv_embeddings':1680,'frozen_baseline_k1_max_abs_error':max(baseline_errors),
            'protected_files_unchanged':len(previous),'frozen_code_unchanged':True,'all_combinations_present':True,'duration_exact_3_seconds':True,
            'bootstrap_replicates':2000,'bootstrap_unit':'probe speaker; fixed enrollment gallery and F0 seed set',
            'new_training':0,'paid_jobs':0}
    write_json(OUT/'verification.json',report);event('verified',**report)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['freeze','main','duration','validate']);args=parser.parse_args()
    try:
        if args.phase=='freeze':freeze()
        elif args.phase=='main':summarize(score_archive(),'main')
        elif args.phase=='duration':duration_inference()
        else:validate()
    except Exception:
        event('failed',requested_phase=args.phase,traceback=traceback.format_exc())
        raise
