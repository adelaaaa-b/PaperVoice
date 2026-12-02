"""Enrollment experiment statistics; explicit shared-identity resampling."""
import numpy as np

def normalize(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<1e-12):raise ValueError('bad_embedding')
    return x/n

def identity_weights(repeats=2000,seed=11032027):
    rng=np.random.default_rng(seed)
    return {sex:np.vstack((np.ones(20),rng.multinomial(20,np.ones(20)/20,size=repeats))) for sex in ['F','M']}

def trial_weights(w,owner,candidate,label):
    return np.where(label,w[:,owner],w[:,owner]*w[:,candidate])

def node_bootstrap_eer(scores,weights,batch=32):
    n,q,m=scores.shape;assert n==m
    owner=np.broadcast_to(np.arange(n)[:,None,None],scores.shape).ravel()
    candidate=np.broadcast_to(np.arange(n)[None,None,:],scores.shape).ravel()
    label=(owner==candidate).astype(int)
    order=np.argsort(-scores.ravel(),kind='stable');s=scores.ravel()[order]
    owner,candidate,label=owner[order],candidate[order],label[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1];result=[]
    for start in range(0,len(weights),batch):
        w=trial_weights(weights[start:start+batch],owner,candidate,label)
        tp=np.cumsum(w*label,axis=1)[:,ends];fp=np.cumsum(w*(1-label),axis=1)[:,ends]
        assert np.all(tp[:,-1]>0) and np.all(fp[:,-1]>0),'degenerate bootstrap draw'
        far=np.column_stack((np.zeros(len(w)),fp/fp[:,-1:]));frr=1-np.column_stack((np.zeros(len(w)),tp/tp[:,-1:]))
        d=far-frr;j=np.argmax(d>=0,axis=1);i=np.arange(len(w));before=np.maximum(j-1,0)
        a=np.divide(-d[i,before],d[i,j]-d[i,before],out=np.zeros(len(w)),where=d[i,j]!=d[i,before])
        v=np.where(d[i,j]==0,far[i,j],far[i,before]+a*(far[i,j]-far[i,before]));result.extend(v.tolist())
    return np.array(result)
