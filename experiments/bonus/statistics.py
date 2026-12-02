"""Read-only attacks on frozen embeddings; no changes to the anonymizer."""
from itertools import combinations
import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(n < 1e-12):
        raise ValueError('nonfinite_or_zero_vector')
    return x / n


def pooled(x, k):
    x = unit(x)
    ids = np.array(list(combinations(range(len(x)), k)), dtype=int)
    return unit(x[ids].mean(axis=1)), ids


def attack_scores(probes, original_gallery, anonymous_gallery, attack):
    """Center only with enrollment-derived means; never estimate from probes."""
    gallery = original_gallery if attack.startswith('OA') else anonymous_gallery
    if attack.endswith('_centered'):
        probes = unit(probes - anonymous_gallery.mean(axis=0))
        gallery = unit(gallery - gallery.mean(axis=0))
    return probes @ gallery.T


def prepared(scores):
    """scores shape: probe speaker, subset, enrollment candidate (same ordering)."""
    n, q, m = scores.shape
    assert n == m and n > 1 and np.isfinite(scores).all()
    labels = np.broadcast_to(np.eye(n, dtype=int)[:, None, :], (n, q, m)).ravel()
    owner = np.repeat(np.arange(n), q * m)
    s = scores.ravel()
    order = np.argsort(-s, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(s[order]) != 0), len(s) - 1]
    return labels[order], owner[order], ends


def bootstrap_eer(scores, weights, batch_size=32):
    """Full ROC crossing, tied scores grouped. Bootstrap unit is probe speaker."""
    labels, owner, ends = prepared(scores)
    results = []
    for start in range(0, len(weights), batch_size):
        w = weights[start:start + batch_size, owner]
        t = np.cumsum(w * labels, axis=1)[:, ends]
        f = np.cumsum(w * (1 - labels), axis=1)[:, ends]
        assert np.all(t[:, -1] > 0) and np.all(f[:, -1] > 0)
        far = np.column_stack((np.zeros(len(w)), f / f[:, -1:]))
        frr = 1 - np.column_stack((np.zeros(len(w)), t / t[:, -1:]))
        d = far - frr
        j = np.argmax(d >= -1e-14, axis=1)
        row = np.arange(len(w))
        dj = d[row, j]
        j0 = np.maximum(j - 1, 0)
        d0 = d[row, j0]
        ratio = np.divide(-d0, dj - d0, out=np.zeros_like(dj), where=dj != d0)
        v = np.where(np.abs(dj) < 1e-14, far[row, j], far[row, j0] + ratio * (far[row, j] - far[row, j0]))
        results.extend(v.tolist())
    return np.array(results)


def top1_by_speaker(scores):
    maximum = scores.max(axis=-1, keepdims=True)
    winners = scores == maximum
    credit = winners / winners.sum(axis=-1, keepdims=True)
    return np.diagonal(credit, axis1=0, axis2=2).mean(axis=0)


def bootstrap_weights(repeats, seed, n=20):
    rng = np.random.default_rng(seed)
    return {s: np.vstack((np.ones(n), rng.multinomial(n, np.ones(n) / n, size=repeats))) for s in ('F', 'M')}
