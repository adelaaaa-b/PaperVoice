"""Independent score replay, resampling checks and artifact audit; no inference."""
from itertools import combinations
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_bonus_multiutterance import OUT, ROOT, MAIN, load_data, rows, check_freeze, now
from speaker_anon.config import digest, write_json
from speaker_anon.uncertainty import weighted_eer


def norm(v):
    v=np.asarray(v,dtype=np.float64)
    return v/np.sqrt(np.sum(v*v))


def main():
    check_freeze();manifest,groups,by,data=load_data()
    f=json.loads((OUT/'diagnostics_frozen.json').read_text())
    assert f['script_sha256']==digest(ROOT/'experiments/bonus/analyze_bonus_diagnostics.py')
    z=np.load(OUT/'scores.npz',allow_pickle=False)
    maximum=0.;checked=0
    for c in ['original','no_vq','vq48','f0_2026','f0_2027','f0_2028']:
        for sex,sids in groups.items():
            og=np.array([norm(sum(norm(data['original'][r['utterance_id']]) for r in by[s,'enroll'])/3) for s in sids])
            ag=np.array([norm(sum(norm(data[c][r['utterance_id']]) for r in by[s,'enroll'])/3) for s in sids])
            for k in [1,3,5]:
                for a in ['OA','AA','OA_centered','AA_centered']:
                    expected=[];eg=og if a.startswith('OA') else ag
                    for sid in sids:
                        single=[]
                        for combo in combinations(by[sid,'test'],k):
                            p=norm(sum(norm(data[c][r['utterance_id']]) for r in combo)/k)
                            if a.endswith('_centered'):
                                p=norm(p-ag.mean(0));g=np.array([norm(v-eg.mean(0)) for v in eg])
                            else:g=eg
                            single.append([float(np.dot(p,v)) for v in g])
                        expected.append(single)
                    error=float(np.max(abs(np.array(expected)-z[f'{c}/{a}/{k}/{sex}'])))
                    assert error<1e-12;maximum=max(maximum,error);checked+=np.array(expected).size
    # Independently reconstruct paired sampling weights, then scalar ROC intervals.
    rng=np.random.default_rng(11032026)
    ws={s:np.vstack([np.ones(20),rng.multinomial(20,np.ones(20)/20,size=2000)]) for s in ['F','M']}
    saved=np.load(OUT/'main_bootstrap.npz',allow_pickle=False);bs_checks=0
    for a in ['OA','AA']:
        for k in [1,3,5]:
            for sex in ['F','M']:
                s=z[f'vq48/{a}/{k}/{sex}'];labels=np.broadcast_to(np.eye(20)[:,None,:],s.shape).ravel()
                for rep in [0,1,19,199,999,2000]:
                    v=weighted_eer(s.ravel(),labels,np.repeat(ws[sex][rep],s.shape[1]*20))
                    assert abs(v-saved[f'vq48/{a}/{k}/{sex}/EER'][rep])<1e-12;bs_checks+=1
    # CSV endpoints and CIs must be exact views of the saved bootstrap arrays.
    for prefix in ['main','duration','diagnostic_duration']:
        b=np.load(OUT/f'{prefix}_bootstrap.npz',allow_pickle=False)
        for r in rows(OUT/f'{prefix}_metrics.csv'):
            for endpoint in ['EER','Top1']:
                v=b[f"{r['condition']}/{r['attack']}/{r['k']}/{r['sex']}/{endpoint}"]
                assert len(v)==2001 and np.isfinite(v).all()
                assert abs(float(r[endpoint])-v[0])<1e-14
                np.testing.assert_allclose([float(r[endpoint+'_lo']),float(r[endpoint+'_hi'])],np.quantile(v[1:],[.025,.975]),atol=1e-14)
    chapter_counts={'disjoint':0,'overlap':0}
    for sids in groups.values():
        for sid in sids:
            a={r['chapter'] for r in by[sid,'enroll']};b={r['chapter'] for r in by[sid,'test']}
            disjoint=not bool(a&b);label=by[sid,'test'][0]['chapter_rule']=='enroll_and_test_chapters_disjoint'
            assert disjoint==label
            chapter_counts['disjoint' if disjoint else 'overlap']+=1
    report={'passed':True,'checked_at':now(),'independently_recomputed_pair_scores':checked,'maximum_score_error':maximum,
            'independent_weighted_ROC_bootstrap_checks':bs_checks,'csv_intervals_match_samples':True,'actual_chapter_counts':chapter_counts,
            'diagnostic_source_unchanged':True,'no_inference_repeated':True}
    write_json(OUT/'independent_verification.json',report);print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
