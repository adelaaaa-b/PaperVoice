"""Versioned deterministic corpus WER and full-ROC interpolated EER."""
import re
import unicodedata
import numpy as np

WER_VERSION = "english_ascii_apostrophe_v1"
EER_VERSION = "full_roc_linear_crossing_v1"

def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'").upper()
    text = re.sub(r"[^A-Z0-9'\s]", " ", text)
    # Apostrophes inside contractions are kept; quotation apostrophes are removed.
    text = re.sub(r"(?<![A-Z0-9])'|'(?![A-Z0-9])", "", text)
    return " ".join(text.split())

def wer(reference, hypothesis):
    if reference is None:
        return {"wer":None, "wer_counts":None, "wer_reason":"reference_missing"}
    r, h = normalize(reference).split(), normalize(hypothesis).split()
    if not r:
        return {"wer":None, "wer_counts":None, "wer_reason":"reference_empty_after_normalization"}
    # tuple=(edit distance,S,D,I); deterministic substitution/deletion/insertion tie order.
    prev = [(j,0,0,j) for j in range(len(h)+1)]
    for i, rw in enumerate(r, 1):
        cur = [(i,0,i,0)]
        for j, hw in enumerate(h, 1):
            if rw == hw:
                cur.append(prev[j-1])
            else:
                a,b,c = prev[j-1],prev[j],cur[j-1]
                cur.append(min([(a[0]+1,a[1]+1,a[2],a[3]),(b[0]+1,b[1],b[2]+1,b[3]),
                                (c[0]+1,c[1],c[2],c[3]+1)], key=lambda v:v[0]))
        prev = cur
    _,s,d,i = prev[-1]
    counts = {"S":s,"D":d,"I":i,"N":len(r)}
    return {"wer":(s+d+i)/len(r),"wer_counts":counts,"wer_reason":None}

def corpus_wer(rows):
    good = [r["wer_counts"] for r in rows if r.get("wer_counts") is not None]
    sums = {k:sum(r[k] for r in good) for k in ("S","D","I","N")}
    return {"wer":sum(sums[k] for k in ("S","D","I"))/sums["N"] if sums["N"] else None,
            "counts":sums,"evaluated":len(good),"requested":len(rows),"algorithm":WER_VERSION}

def eer(scores, labels):
    s,y = np.asarray(scores,dtype=float), np.asarray(labels,dtype=int)
    if len(s)!=len(y) or not np.isfinite(s).all() or not set(y).issubset({0,1}):
        raise ValueError("invalid_scores_or_labels")
    p, n = int(y.sum()), int(len(y)-y.sum())
    if not p or not n:
        return {"eer":None,"reason":"missing_positive_or_negative","positive":p,"negative":n,"algorithm":EER_VERSION}
    order = np.argsort(-s, kind="stable")
    s,y = s[order],y[order]
    ends = np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    tp, fp = np.r_[0,np.cumsum(y)[ends]], np.r_[0,np.cumsum(1-y)[ends]]
    far,frr = fp/n,1-tp/p
    delta = far-frr
    j = int(np.flatnonzero(delta>=0)[0])
    if delta[j] == 0:
        e = far[j]
    else:
        w = -delta[j-1]/(delta[j]-delta[j-1])
        e = far[j-1]+w*(far[j]-far[j-1])
    return {"eer":float(e),"reason":None,"positive":p,"negative":n,"algorithm":EER_VERSION}

def l2(x):
    x=np.asarray(x,dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all() or np.linalg.norm(x)<1e-12:
        raise ValueError("invalid_embedding")
    return x/np.linalg.norm(x)

def enroll(vectors):
    if len(vectors)!=3:
        raise ValueError("enrollment_requires_3_embeddings")
    return l2(np.mean([l2(x) for x in vectors],axis=0))

