import copy
import numpy as np
import pytest
from speaker_anon.evidence import validate_coverage
from speaker_anon.benchmark import build_trials,PROTOCOLS
from speaker_anon.uncertainty import weighted_eer
from speaker_anon.uncertainty import bootstrap
from speaker_anon.metrics import eer

def test_duplicate_score_cannot_pass_count_gate():
    rows=[{"speaker_id":f"{sex}{s}","sex":sex,"utterance_id":f"{sex}{s}_{u}","role":"enroll" if u<3 else "test"}
          for sex in ("M","F") for s in range(2) for u in range(10)]
    trials=build_trials(rows)
    asr=[{"condition":c,"utterance_id":r["utterance_id"]} for c in ("original","no_vq","vq48") for r in rows if r["role"]=="test"]
    assert validate_coverage(rows,asr,trials,trials,("original","no_vq","vq48"),PROTOCOLS)
    broken=copy.deepcopy(trials);broken[1]=broken[0]
    with pytest.raises(ValueError,match="scores_coverage_mismatch"):
        validate_coverage(rows,asr,broken,trials,("original","no_vq","vq48"),PROTOCOLS)
    broken_asr=copy.deepcopy(asr);broken_asr[1]=broken_asr[0]
    with pytest.raises(ValueError,match="asr_coverage_mismatch"):
        validate_coverage(rows,broken_asr,trials,trials,("original","no_vq","vq48"),PROTOCOLS)

def test_weighted_eer_matches_explicit_replication_with_ties():
    scores=np.array([.1,.2,.2,.4,.8,.8]);labels=np.array([0,1,0,1,1,0]);weights=np.array([2,3,0,1,2,4])
    expanded=eer(np.repeat(scores,weights),np.repeat(labels,weights))["eer"]
    assert weighted_eer(scores,labels,weights)==pytest.approx(expanded)
    assert weighted_eer(scores,labels,np.ones(6))==pytest.approx(eer(scores,labels)["eer"])

def test_paired_cluster_bootstrap_preserves_identical_conditions():
    rows=[{"speaker_id":f"{sex}{s}","sex":sex,"utterance_id":f"{sex}{s}_{u}","role":"enroll" if u<3 else "test"}
          for sex in ("M","F") for s in range(2) for u in range(10)]
    conditions=("original","no_vq","vq48")
    asr=[{**r,"condition":c,"wer_counts":{"S":int(r['speaker_id'].endswith('1')),"D":0,"I":0,"N":5}}
         for c in conditions for r in rows if r['role']=='test']
    trials=build_trials(rows)
    scores=[{**t,"score":.9 if t['label'] else .1} for t in trials]
    result=bootstrap(rows,asr,scores,conditions,PROTOCOLS,repeats=30)
    assert result['samples']['WER/original']==result['samples']['WER/vq48']
    assert len(set(result['samples']['WER/original']))>1
    assert result['ci95']['EER/OO']==[0.,0.]
