import numpy as np
from speaker_anon.main_statistics import prepare_eer,fast_eer,paired_statistics
from speaker_anon.uncertainty import weighted_eer
from speaker_anon.benchmark import build_trials,PROTOCOLS

def test_sorted_eer_handles_zero_weight_ties():
    rng=np.random.default_rng(17)
    for _ in range(30):
        scores=rng.choice([.1,.2,.3,.4],40);labels=np.tile([0,1],20);idx=np.repeat(np.arange(4),10)
        weights=rng.integers(0,4,4)
        if not weights.any():weights[0]=1
        actual=fast_eer(prepare_eer(scores,labels,idx),weights)
        assert abs(actual-weighted_eer(scores,labels,weights[idx]))<1e-12

def test_three_seed_average_paired_not_pooled():
    rows=[dict(speaker_id=f'{s}{i}',sex=s,utterance_id=f'{s}{i}_{u}',role='enroll' if u<3 else 'test') for s in ('M','F') for i in range(2) for u in range(10)]
    conds=['original','no_vq','vq48','f0_2026','f0_2027','f0_2028'];f0=conds[3:]
    protocols=PROTOCOLS+[(p+'_'+c,'original' if p=='OA' else c,c) for c in f0 for p in ('OA','AA')]
    records=[{**r,'condition':c,'wer_counts':{'S':int(r['speaker_id'].endswith('1')),'D':0,'I':0,'N':10}} for c in conds for r in rows if r['role']=='test']
    trials=build_trials(rows);scores=[{**t,'score':.9 if t['label'] else .1} for t in trials]
    for c in f0:
        scores += [{**t,'protocol':t['protocol'].replace('vq48',c),'score':.9 if t['label'] else .1} for t in trials if t['protocol'].endswith('vq48')]
    stats,samples=paired_statistics(rows,records,scores,conds,protocols,f0,repeats=30)
    assert np.allclose(samples['all/WER/f0_mean'],samples['all/WER/vq48'])
    for s in ('all','M','F'):
        for endpoint in ('WER','OA_EER','AA_EER'):
            r=stats['comparisons'][f'{s}/f0_mean_minus_vq48/{endpoint}']
            assert abs(r['difference'])<1e-12 and max(abs(x) for x in r['ci95'])<1e-12
