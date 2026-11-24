import numpy as np
import pytest
from speaker_anon.bonus_statistics import unit, pooled, attack_scores, bootstrap_eer, top1_by_speaker
from speaker_anon.uncertainty import weighted_eer


def test_cluster_eer_matches_independent_scalar_with_ties_and_zeros():
    rng = np.random.default_rng(12)
    scores = np.round(rng.normal(size=(4, 7, 4)), 1)
    weights = np.array([[1,1,1,1], [4,0,0,0], [0,2,0,2], [0,0,1,3]])
    y = np.broadcast_to(np.eye(4)[:,None,:], scores.shape).ravel()
    expected = [weighted_eer(scores.ravel(), y, np.repeat(w, 28)) for w in weights]
    np.testing.assert_allclose(bootstrap_eer(scores, weights, batch_size=2), expected, atol=1e-14)


def test_all_combinations_and_duplicate_control():
    rng = np.random.default_rng(9)
    x = unit(rng.normal(size=(7,8)))
    for k, count in [(1,7),(3,35),(5,21)]:
        v, ids = pooled(x, k)
        assert len(v) == count and len(set(map(tuple, ids))) == count
        np.testing.assert_allclose(v, unit(x[ids].mean(axis=1)))
        np.testing.assert_allclose(unit(np.repeat(x[:,None,:], k, axis=1).mean(axis=1)), x, atol=1e-14)


def test_top1_ties_and_perfect():
    np.testing.assert_allclose(top1_by_speaker(np.ones((4,3,4))), .25)
    np.testing.assert_allclose(top1_by_speaker(np.repeat(np.eye(4)[:,None,:],3,axis=1)), 1)
    assert bootstrap_eer(np.repeat(np.eye(4)[:,None,:],3,axis=1), np.ones((1,4)))[0] == 0


def test_centering_uses_only_gallery_and_rejects_invalid_vectors():
    rng=np.random.default_rng(1)
    e=unit(rng.normal(size=(4,8)));a=unit(rng.normal(size=(4,8)));p=unit(rng.normal(size=(7,8)))
    expected=unit(p-a.mean(0))@unit(e-e.mean(0)).T
    np.testing.assert_allclose(attack_scores(p,e,a,'OA_centered'),expected)
    with pytest.raises(ValueError):unit(np.zeros((2,8)))
