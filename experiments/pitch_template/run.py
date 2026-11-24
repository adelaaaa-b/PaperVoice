"""Prosody replacement experiment. Run from the project root."""
import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'src')]
from speaker_anon.config import load_config, digest, write_json
from speaker_anon.audio import preprocess, save_audio
from speaker_anon.anonymizer import Anonymizer
from speaker_anon.asv import ASV
from speaker_anon.asr_client import ASRClient
from speaker_anon.metrics import wer, eer
from speaker_anon.enrollment_statistics import node_bootstrap_eer, normalize

OUT = ROOT/'outputs/benchmarks/pitch_template_20261108_v2'
CONDITIONS = ('vq48','template')
REPEATS = 2000

class PitchTemplate:
    def set_voiced_mask(self, mask):
        self.mask = mask.detach().bool()

    def __call__(self, pitch):
        mask = self.mask.to(pitch.device)
        assert mask.shape == pitch.shape and pitch.shape[0] == 1 and pitch.shape[1] == 1
        voiced = mask.flatten().cpu().numpy()
        edges = np.diff(np.r_[False, voiced, False].astype(int))
        output = pitch.clone()
        runs = list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))
        for first, last in runs:
            length = last - first
            phase = (torch.arange(length,device=pitch.device,dtype=pitch.dtype)+0.5)/length
            output[0,0,first:last] = 0.75*torch.cos(torch.pi*phase)
        assert torch.equal(output[~mask],pitch[~mask]) and torch.isfinite(output).all()
        self.trace = {'voiced_frames':int(mask.sum()),'runs':len(runs),'amplitude_normalized':0.75}
        return output

def rank(item):
    return hashlib.sha256(('pitch-template-v1:'+str(item)).encode()).digest()

def plan():
    if (OUT/'protocol.json').exists():
        return
    OUT.mkdir(parents=True,exist_ok=True)
    root = ROOT/'data/LibriSpeech'
    with (ROOT/'outputs/benchmarks/dev_debug/manifest.csv').open() as file:
        pilot = list(csv.DictReader(file))
    used = {r['speaker_id'] for r in pilot}
    with (ROOT/'data/manifests/test_main40.csv').open() as file:
        used.update(r['speaker_id'] for r in csv.DictReader(file))
    chosen = []
    for sex in ('F','M'):
        eligible = []
        for line in (root/'SPEAKERS.TXT').read_text().splitlines():
            fields = [x.strip() for x in line.split('|')]
            if len(fields)<4 or fields[1:3]!=[sex,'dev-clean'] or fields[0] in used:
                continue
            sid = fields[0]
            files = [p for p in (root/'dev-clean'/sid).rglob('*.flac') if 3<=sf.info(p).duration<=12]
            chapters = sorted({p.parent for p in files},key=lambda p:rank(p.name))
            for chapter in chapters:
                enroll = sorted((p for p in files if p.parent==chapter),key=lambda p:rank(p.stem))
                test = sorted((p for p in files if p.parent!=chapter),key=lambda p:rank(p.stem))
                if len(enroll)>=3 and len(test)>=7:
                    eligible.append((sid,enroll[:3],test[:7]))
                    break
        assert len(eligible)>=12
        for sid,enroll,test in sorted(eligible,key=lambda x:rank(x[0]))[:12]:
            for role,files in [('enroll',enroll),('test',test)]:
                for p in files:
                    txt = next(p.parent.glob('*.trans.txt')).read_text().splitlines()
                    ref = dict(line.split(' ',1) for line in txt)[p.stem]
                    chosen.append(dict(speaker_id=sid,sex=sex,role=role,utterance_id=p.stem,path=str(p.relative_to(ROOT)),reference_text=ref))
    assert len(chosen)==240
    for r in pilot+chosen:
        r['input_sha256']=digest(ROOT/r['path'])
    assert len({r['input_sha256'] for r in pilot+chosen})==260
    write_json(OUT/'data.json',{'pilot':pilot,'holdout':chosen})
    write_json(OUT/'protocol.json',{
        'at':datetime.now(timezone.utc).isoformat(),'source_sha256':digest(Path(__file__)),'data_sha256':digest(OUT/'data.json'),
        'method':'Replace each voiced run of L frames by 0.75*cos(pi*(t+0.5)/L) in normalized F0 units, unvoiced untouched. Fixed before results.',
        'pilot':'Two existing dev debug speakers. Technical feasibility and WER only. Stop before holdout if candidate WER exceeds baseline by >5 percentage points.',
        'holdout':'24 fresh dev-clean speakers, 12 of each sex, 3 enroll and 7 test from disjoint chapters. Main40 and pilot IDs excluded.',
        'attack':'Matched AA, same transform on both sides. Primary k=5, secondary k=1/3 and OA; all test subsets; target 6081.',
        'criteria':'Baseline AA EER(k1)-EER(k5)>0; candidate minus baseline AA k5 >=2 percentage points with paired 95% lower bound >0; closer to chance; upper 95% bound for candidate minus baseline WER <=1 percentage point.',
        'uncertainty':'2000 sex-stratified joint identity draws, seed 8112026; same weights for both conditions; corpus WER word-weighted; seeds and observations fixed.',
        'quality':'Blind paired audio samples for human review; no MOS implied. No parameter changes after holdout.',
    })

def infer(phase, rows):
    config = load_config()
    torch.manual_seed(config['seed'])
    asr=ASRClient(config)
    assert asr.ready()[0]
    anon=Anonymizer(config)
    asv=ASV(config)
    folder=OUT/phase
    with FileLock(str(ROOT/'outputs/compute.lock'), timeout=180):
        for idx,r in enumerate(rows):
            uid=r['utterance_id']
            for cond in CONDITIONS:
                record=folder/cond/(uid+'.json')
                wav=record.with_suffix('.wav')
                if record.exists():
                    previous=json.loads(record.read_text())
                    assert digest(wav)==previous['wav_sha256'] and previous['input_sha256']==r['input_sha256']
                    continue
                assert digest(ROOT/r['path'])==r['input_sha256']
                x,_=preprocess(ROOT/r['path'],config)
                y,trace,_=anon.convert(x,'vq48',None if cond=='vq48' else PitchTemplate())
                save_audio(wav,y,config)
                hypothesis=asr.transcribe(wav) if r['role']=='test' else None
                write_json(record,{'input_sha256':r['input_sha256'],'wav_sha256':digest(wav),'embedding':asv.embed(wav).tolist(),
                    'hypothesis':hypothesis,'wer_counts':wer(r['reference_text'],hypothesis)['wer_counts'] if hypothesis is not None else None,
                    'transform':trace.get('f0_perturbation')})
            if (idx+1)%10==0: print(phase,idx+1,'/',len(rows),flush=True)

def records(phase,cond,rows):
    return {r['utterance_id']:json.loads((OUT/phase/cond/(r['utterance_id']+'.json')).read_text()) for r in rows}

def analyze(phase,rows):
    rng=np.random.default_rng(8112026)
    sexes={s:sorted({r['speaker_id'] for r in rows if r['sex']==s}) for s in ['F','M']}
    ids=sexes['F']+sexes['M']
    weights={s:np.vstack([np.ones(len(v)),rng.multinomial(len(v),[1/len(v)]*len(v),size=REPEATS)]) for s,v in sexes.items()}
    allweights=np.hstack([weights['F'],weights['M']])
    result={}; samples={}; raw={}
    for cond in CONDITIONS:
        rec=records(phase,cond,rows)
        counts=[]
        for sid in ids:
            word=[rec[r['utterance_id']]['wer_counts'] for r in rows if r['role']=='test' and r['speaker_id']==sid]
            counts.append([sum(v['S']+v['D']+v['I'] for v in word),sum(v['N'] for v in word)])
        numer,denom=np.array(counts).T
        samples[cond,'WER']=(allweights@numer)/(allweights@denom)
        if phase=='pilot':continue
        for k in [1,3,5]:
            for attack in ['AA','OA']:
                estimates=[]
                for sex,sids in sexes.items():
                    gallery=[];probes=[]
                    for sid in sids:
                        en=[r for r in rows if r['speaker_id']==sid and r['role']=='enroll']
                        test=[r for r in rows if r['speaker_id']==sid and r['role']=='test']
                        if attack=='AA':
                            ev=[rec[r['utterance_id']]['embedding'] for r in en]
                        else:
                            ev=[original[r['utterance_id']] for r in en]
                        gallery.append(normalize(normalize(ev).mean(0)))
                        t=normalize([rec[r['utterance_id']]['embedding'] for r in test])
                        probes.append([normalize(t[list(combo)].mean(0)) for combo in itertools.combinations(range(7),k)])
                    scores=np.array(probes)@np.array(gallery).T
                    raw[f'{cond}/{attack}/{k}/{sex}']=scores
                    est=node_bootstrap_eer(scores,weights[sex])
                    y=np.broadcast_to(np.eye(len(sids))[:,None,:],scores.shape)
                    assert abs(est[0]-eer(scores.ravel(),y.ravel())['eer'])<1e-12
                    estimates.append(est)
                samples[cond,f'{attack}{k}']=np.mean(estimates,axis=0)
    metrics=sorted(key for c,key in samples if c=='vq48')
    for m in metrics:
        base=samples['vq48',m];new=samples['template',m];delta=100*(new-base)
        result[m]={'baseline_percent':100*base[0],'candidate_percent':100*new[0],'delta_pp':delta[0],'delta_ci95_pp':np.quantile(delta[1:],[.025,.975]).tolist()}
    if phase=='holdout':
        delta=100*(samples['vq48','AA1']-samples['vq48','AA5'])
        result['baseline_risk']={'difference_pp':delta[0],'ci95_pp':np.quantile(delta[1:],[.025,.975]).tolist()}
        a=result['AA5'];w=result['WER']
        result['criteria_met']=bool(delta[0]>0 and a['delta_pp']>=2 and a['delta_ci95_pp'][0]>0 and abs(a['candidate_percent']-50)<abs(a['baseline_percent']-50) and w['delta_ci95_pp'][1]<=1)
        np.savez_compressed(OUT/'trial_scores.npz',**raw)
        np.savez_compressed(OUT/'bootstrap.npz',**{f'{a}/{b}':v for (a,b),v in samples.items()})
    write_json(OUT/(phase+'_results.json'),result)
    print(result,flush=True)
    return result

if __name__=='__main__':
    plan(); protocol=json.loads((OUT/'protocol.json').read_text())
    assert digest(Path(__file__))==protocol['source_sha256'] and digest(OUT/'data.json')==protocol['data_sha256']
    data=json.loads((OUT/'data.json').read_text())
    infer('pilot',data['pilot']);pilot=analyze('pilot',data['pilot'])
    if pilot['WER']['delta_pp']>5:sys.exit('Stopped: pilot utility threshold exceeded')
    infer('holdout',data['holdout'])
    original={};asv=ASV(load_config())
    with FileLock(str(ROOT/'outputs/compute.lock'), timeout=180):
        for r in data['holdout']:
            if r['role']=='enroll':original[r['utterance_id']]=asv.embed(ROOT/r['path']).tolist()
    write_json(OUT/'original_gallery.json',original)
    analyze('holdout',data['holdout'])
