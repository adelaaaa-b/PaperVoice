"""Paired probe-speaker bootstrap, conditional on the fixed enrollment cohort.

All trials from a test speaker travel together; enrollment templates stay fixed.
This avoids treating 9,800 correlated pairs as independent observations. It is
not an unconditional interval over new enrollment populations or recording sites.
"""
import numpy as np

def weighted_eer(scores,labels,weights):
    s=np.asarray(scores,float);y=np.asarray(labels,int);w=np.asarray(weights,float)
    if not (len(s)==len(y)==len(w)) or not np.isfinite(s).all() or not np.isfinite(w).all() or (w<0).any():
        raise ValueError("invalid_weighted_eer_input")
    if not set(y).issubset({0,1}):raise ValueError("invalid_labels")
    keep=w>0;s,y,w=s[keep],y[keep],w[keep]
    p=float(w[y==1].sum());n=float(w[y==0].sum())
    if not p or not n:return None
    order=np.argsort(-s,kind="stable");s,y,w=s[order],y[order],w[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    far=np.r_[0,np.cumsum(w*(1-y))[ends]]/n
    frr=1-np.r_[0,np.cumsum(w*y)[ends]]/p
    delta=far-frr;j=int(np.flatnonzero(delta>=-1e-14)[0])
    if abs(delta[j])<1e-14:return float(far[j])
    alpha=-delta[j-1]/(delta[j]-delta[j-1])
    return float(far[j-1]+alpha*(far[j]-far[j-1]))

def bootstrap(manifest,asr,scores,conditions,protocols,repeats=2000,seed=104729):
    speakers={r["speaker_id"]:r["sex"] for r in manifest}
    groups={sex:sorted(s for s in speakers if speakers[s]==sex) for sex in ("M","F")}
    sids=groups["M"]+groups["F"];index={s:i for i,s in enumerate(sids)}
    error={c:np.zeros(len(sids)) for c in conditions};words={c:np.zeros(len(sids)) for c in conditions}
    for r in asr:
        i=index[r["speaker_id"]];c=r["condition"];v=r["wer_counts"]
        error[c][i]+=v["S"]+v["D"]+v["I"];words[c][i]+=v["N"]
    cached={}
    for p,_,_ in protocols:
        for sex in ("M","F"):
            rs=[r for r in scores if r["protocol"]==p and r["sex"]==sex]
            cached[p,sex]=(np.array([float(r["score"]) for r in rs]),np.array([int(r["label"]) for r in rs]),
                           np.array([index[r["test_speaker_id"]] for r in rs]))
    rng=np.random.default_rng(seed)
    samples={"WER/"+c:[] for c in conditions}
    samples.update({"EER/"+p:[] for p,_,_ in protocols})
    for _ in range(repeats):
        weights=np.zeros(len(sids))
        for sex in ("M","F"):
            g=np.array([index[s] for s in groups[sex]])
            weights+=np.bincount(rng.choice(g,size=len(g),replace=True),minlength=len(sids))
        for c in conditions:samples["WER/"+c].append(float(weights@error[c]/(weights@words[c])))
        for p,_,_ in protocols:
            es=[]
            for sex in ("M","F"):
                s,y,idx=cached[p,sex];es.append(weighted_eer(s,y,weights[idx]))
            samples["EER/"+p].append(float(np.mean(es)))
    return {"method":"paired_sex_stratified_probe_speaker_bootstrap_fixed_enrollment",
        "replicates":repeats,"seed":seed,"scope":"Conditional on fixed enrollment cohort and noise realization; not unconditional generalization intervals.",
        "ci95":{k:[float(x) for x in np.quantile(v,[.025,.975])] for k,v in samples.items()},
        "samples":samples}
