"""Explicitly exploratory follow-up, frozen after main results, before its scoring."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_bonus_multiutterance import OUT, MAIN, ROOT, load_data, make_galleries, rows, csvwrite, check_freeze, now, event, summarize
from speaker_anon.config import write_json, digest
from speaker_anon.bonus_statistics import unit, attack_scores, bootstrap_eer


def main():
    check_freeze()
    plan={'status':'exploratory_followup','frozen_at_utc':now(),
          'reason':'Main OA VQ48 delta is near zero; predeclared AA contrast is negative. Check matched-enrollment duration controls and chapter-overlap sensitivity without changing the primary endpoint.',
          'already_known_results':['main_metrics.csv','main_contrasts.csv','duration_metrics.csv'],
          'duration':'Reuse all 1680 frozen 3-second embeddings; report all four attacks, both original and VQ48, k=1/3/5.',
          'chapters':'VQ48 OA and AA, k=1/3/5, both disjoint and overlapping enrollment/test chapter groups; all 20 enrollment candidates stay fixed for each sex.',
          'uncertainty':'2000 sex-stratified paired probe-speaker bootstrap, fixed gallery; chapter strata resample only eligible speakers; seed 11032026.',
          'interpretation':'Descriptive follow-up, not independent confirmation; no tuning, no selection of best test, no primary redefinition.',
          'script_sha256':digest(Path(__file__))}
    freeze=OUT/'diagnostics_frozen.json'
    if freeze.exists():
        assert json.loads(freeze.read_text())['script_sha256']==plan['script_sha256']
    else:write_json(freeze,plan)
    manifest,groups,by,data=load_data();galleries=make_galleries(groups,by,data)
    cache=np.load(OUT/'duration/embeddings.npz',allow_pickle=False);scores={}
    for c in ['original','vq48']:
        for sex,sids in groups.items():
            for k in [1,3,5]:
                for a in ['OA','AA','OA_centered','AA_centered']:
                    scores[f'{c}/{a}/{k}/{sex}']=np.array([attack_scores(np.array([unit(cache[f'{c}__{sid}__{k}__{panel}']) for panel in range(7)]),galleries['original',sex],galleries[c,sex],a) for sid in sids])
    existing=np.load(OUT/'duration_scores.npz',allow_pickle=False)
    assert all(np.array_equal(scores[k],existing[k]) for k in existing.files)
    np.savez_compressed(OUT/'diagnostic_duration_scores.npz',**scores)
    summarize(scores,'diagnostic_duration')
    z=np.load(OUT/'scores.npz',allow_pickle=False);records=[];samples={};rng=np.random.default_rng(11032026)
    for subgroup in ['disjoint','overlap']:
        weights={};counts={}
        for sex,sids in groups.items():
            eligible=np.array([i for i,sid in enumerate(sids) if (by[sid,'test'][0]['chapter_rule']=='enroll_and_test_chapters_disjoint')==(subgroup=='disjoint')])
            assert len(eligible)>1
            w=np.zeros((2001,20));w[0,eligible]=1
            w[1:,eligible]=rng.multinomial(len(eligible),np.ones(len(eligible))/len(eligible),size=2000)
            weights[sex]=w;counts[sex]=len(eligible)
        for a in ['OA','AA']:
            for k in [1,3,5]:
                vals={sex:bootstrap_eer(z[f'vq48/{a}/{k}/{sex}'],weights[sex]) for sex in ['F','M']}
                vals['all']=(vals['F']+vals['M'])/2
                for sex,v in vals.items():
                    samples[f'{subgroup}/{a}/{k}/{sex}']=v
                    lo,hi=np.quantile(v[1:],[.025,.975])
                    records.append({'subgroup':subgroup,'attack':a,'k':k,'sex':sex,'speakers':counts.get(sex,sum(counts.values())),
                                    'EER':float(v[0]),'lo':float(lo),'hi':float(hi)})
    contrasts=[]
    for g in ['disjoint','overlap']:
        for a in ['OA','AA']:
            for sex in ['F','M','all']:
                d=samples[f'{g}/{a}/5/{sex}']-samples[f'{g}/{a}/1/{sex}'];lo,hi=np.quantile(d[1:],[.025,.975])
                contrasts.append({'subgroup':g,'attack':a,'sex':sex,'difference':float(d[0]),'lo':float(lo),'hi':float(hi)})
    csvwrite(OUT/'chapter_metrics.csv',records);csvwrite(OUT/'chapter_contrasts.csv',contrasts)
    np.savez_compressed(OUT/'chapter_bootstrap.npz',**samples)
    event('exploratory_diagnostics_completed',note='Do not treat as independent confirmation or replace the primary endpoint.')


if __name__=='__main__':main()
