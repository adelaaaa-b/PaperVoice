"""Paired, sex-stratified probe-speaker intervals with fixed enrollment/seed set."""
import numpy as np
from core.uncertainty import weighted_eer

def prepare_eer(scores,labels,indices):
    s=np.asarray(scores,float);y=np.asarray(labels,int);idx=np.asarray(indices,int)
    assert np.isfinite(s).all() and set(y).issubset({0,1})
    order=np.argsort(-s,kind='stable');s,y,idx=s[order],y[order],idx[order]
    return y,idx,np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]

def fast_eer(prepared,weights):
    y,idx,ends=prepared;w=weights[idx];p=float(w@y);n=float(w@(1-y))
    assert p>0 and n>0
    far=np.r_[0,np.cumsum(w*(1-y))[ends]]/n
    frr=1-np.r_[0,np.cumsum(w*y)[ends]]/p
    delta=far-frr;j=int(np.flatnonzero(delta>=-1e-14)[0])
    if abs(delta[j])<1e-14:return float(far[j])
    alpha=-delta[j-1]/(delta[j]-delta[j-1])
    return float(far[j-1]+alpha*(far[j]-far[j-1]))

def paired_statistics(manifest,records,scores,conditions,protocols,f0_conditions,repeats=2000,seed=104729,progress=None):
    sexes={r['speaker_id']:r['sex'] for r in manifest}
    groups={s:sorted(k for k,v in sexes.items() if v==s) for s in ('M','F')}
    sids=groups['M']+groups['F'];index={s:i for i,s in enumerate(sids)}
    masks={s:np.array([sexes[k]==s for k in sids]) for s in ('M','F')};masks['all']=np.ones(len(sids),bool)
    errors={c:np.zeros(len(sids)) for c in conditions};words={c:np.zeros(len(sids)) for c in conditions}
    for r in records:
        i=index[r['speaker_id']];c=r['condition'];v=r['wer_counts']
        errors[c][i]+=v['S']+v['D']+v['I'];words[c][i]+=v['N']
    cached={}
    for p,_,_ in protocols:
        for sex in ('M','F'):
            group=[r for r in scores if r['protocol']==p and r['sex']==sex]
            cached[p,sex]=prepare_eer([float(r['score']) for r in group],[int(r['label']) for r in group],[index[r['test_speaker_id']] for r in group])
    def calculate(weights):
        out={}
        for c in conditions:
            for sex in ('all','M','F'):
                w=weights*masks[sex];out[f'{sex}/WER/{c}']=float(w@errors[c]/(w@words[c]))
        for p,_,_ in protocols:
            for sex in ('M','F'):out[f'{sex}/EER/{p}']=fast_eer(cached[p,sex],weights)
            out[f'all/EER/{p}']=(out[f'M/EER/{p}']+out[f'F/EER/{p}'])/2
        for sex in ('all','M','F'):
            out[f'{sex}/WER/f0_mean']=float(np.mean([out[f'{sex}/WER/{c}'] for c in f0_conditions]))
            for prefix in ('OA','AA'):
                out[f'{sex}/EER/{prefix}_f0_mean']=float(np.mean([out[f'{sex}/EER/{prefix}_{c}'] for c in f0_conditions]))
        return out
    points=calculate(np.ones(len(sids)));samples={k:[] for k in points};rng=np.random.default_rng(seed)
    for rep in range(repeats):
        weights=np.zeros(len(sids))
        for sex in ('M','F'):
            g=np.array([index[s] for s in groups[sex]])
            weights+=np.bincount(rng.choice(g,len(g),replace=True),minlength=len(sids))
        for k,v in calculate(weights).items():samples[k].append(v)
        if progress and (rep+1)%100==0:progress(rep+1,repeats)
    estimates={k:{'estimate':v,'ci95':np.quantile(samples[k],[.025,.975]).tolist()} for k,v in points.items()}
    comparisons={}
    for sex in ('all','M','F'):
        for a,b in [('no_vq','original'),('vq48','no_vq'),('f0_mean','vq48')]+[(c,'vq48') for c in f0_conditions]:
            for endpoint in ('WER','OA_EER','AA_EER'):
                def key(c):
                    if endpoint=='WER':return f'{sex}/WER/{c}'
                    return f'{sex}/EER/'+('OO' if c=='original' else endpoint[:2]+'_'+c)
                ka,kb=key(a),key(b);delta=np.array(samples[ka])-np.array(samples[kb])
                comparisons[f'{sex}/{a}_minus_{b}/{endpoint}']={'difference':points[ka]-points[kb],'ci95':np.quantile(delta,[.025,.975]).tolist()}
    return {'method':'paired sex-stratified probe-speaker bootstrap','enrollment':'fixed cohort','noise_seeds':'fixed three realized seeds; no seed resampling','replicates':repeats,'seed':seed,'unit':'proportion; x100 gives percent or percentage points','estimates':estimates,'comparisons':comparisons},samples
