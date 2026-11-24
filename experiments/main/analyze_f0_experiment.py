"""Analysis only: reads saved outputs; never reruns or tunes inference."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from speaker_anon.config import write_json,digest
from speaker_anon.dataset import read_manifest
from speaker_anon.metrics import eer,corpus_wer
from speaker_anon.uncertainty import bootstrap
from run_f0_experiment import CONDITIONS,CONDITION,ALL_PROTOCOLS

def main_bootstrap(root):
    main=root/'seed_2026'
    signature={name:digest(main/name) for name in ('manifest.csv','asr_results.jsonl','scores.csv')}
    signature['analysis_code']=digest(ROOT/'src/speaker_anon/uncertainty.py')
    cache=root/'main_bootstrap.json'
    if cache.exists():
        saved=json.loads(cache.read_text())
        if saved['signature']==signature:return saved['statistics']
    rows=read_manifest(main/'manifest.csv')
    asr=[json.loads(x) for x in (main/'asr_results.jsonl').read_text().splitlines()]
    stats=bootstrap(rows,asr,read_manifest(main/'scores.csv'),CONDITIONS,ALL_PROTOCOLS)
    write_json(cache,{'signature':signature,'statistics':stats})
    return stats

def analyze(root):
    runs=sorted(root.glob('seed_*'))
    assert len(runs)==3 and all((p/'verification.json').exists() for p in runs)
    main=root/'seed_2026';metrics=json.loads((main/'metrics.json').read_text())
    rows=read_manifest(main/'manifest.csv')
    asr=[json.loads(x) for x in (main/'asr_results.jsonl').read_text().splitlines()]
    scores=read_manifest(main/'scores.csv')
    stats=main_bootstrap(root)
    samples=stats.pop('samples')
    main_effects={}
    for name,a,b in (('WER','WER/'+CONDITION,'WER/vq48'),('OA_EER','EER/OA_'+CONDITION,'EER/OA_vq48'),('AA_EER','EER/AA_'+CONDITION,'EER/AA_vq48')):
        difference=np.array(samples[a])-np.array(samples[b])
        point=(metrics['wer'][CONDITION]['wer']-metrics['wer']['vq48']['wer']) if name=='WER' else (
            metrics['eer'][name[:2]+'_'+CONDITION]['sex_macro_eer']-metrics['eer'][name[:2]+'_vq48']['sex_macro_eer'])
        main_effects[name]={'difference':point,'ci95':np.quantile(difference,[.025,.975]).tolist(),
            'unit':'proportion; multiply by 100 for percentage points'}
    stats['paired_fourth_minus_vq48']=main_effects
    # Remove both enrollment and probe trials of one speaker: descriptive sensitivity,
    # not a second confidence interval and not selection of a favorable subset.
    loo=[]
    for sid in sorted({r['speaker_id'] for r in rows}):
        item={'omitted_speaker':sid,'delta':{}}
        for prefix in ('OA','AA'):
            results={}
            for condition in ('vq48',CONDITION):
                group=[r for r in scores if r['protocol']==prefix+'_'+condition and r['enroll_speaker_id']!=sid and r['test_speaker_id']!=sid]
                results[condition]=np.mean([eer([float(r['score']) for r in group if r['sex']==sex],
                    [int(r['label']) for r in group if r['sex']==sex])['eer'] for sex in ('M','F')])
            item['delta'][prefix]=float(results[CONDITION]-results['vq48'])
        loo.append(item)
    repeats=[]
    for run in runs:
        m=json.loads((run/'metrics.json').read_text())
        repeats.append({'seed':int(run.name.split('_')[1]),'wer':m['wer'][CONDITION]['wer'],
            'oa_eer':m['eer']['OA_'+CONDITION]['sex_macro_eer'],'aa_eer':m['eer']['AA_'+CONDITION]['sex_macro_eer'],
            'total_seconds':m['execution_counts']['total_seconds'],'noise':m['f0_noise'],
            'metrics_sha256':digest(run/'metrics.json')})
    repeats_summary={k:{'mean':float(np.mean([r[k] for r in repeats])),
        'sd':float(np.std([r[k] for r in repeats],ddof=1)),
        'min':min(r[k] for r in repeats),'max':max(r[k] for r in repeats)} for k in ('wer','oa_eer','aa_eer')}
    texts={(r['condition'],r['utterance_id']):r for r in asr}
    cases=[]
    for row in rows:
        if row['role']!='test':continue
        uid=row['utterance_id'];a=texts['vq48',uid];b=texts[CONDITION,uid]
        delta=sum(b['wer_counts'][k]-a['wer_counts'][k] for k in ('S','D','I'))
        cases.append({'utterance_id':uid,'speaker_id':row['speaker_id'],'reference':row['reference_text'],
            'extra_word_errors':delta,'original':texts['original',uid]['transcript'],'vq48':a['transcript'],
            'f0':b['transcript'],'vq48_wer':a['wer'],'f0_wer':b['wer']})
    cases.sort(key=lambda r:(r['extra_word_errors'],r['utterance_id']))
    change={'improved':sum(r['extra_word_errors']<0 for r in cases),'unchanged_error_count':sum(r['extra_word_errors']==0 for r in cases),
            'worsened':sum(r['extra_word_errors']>0 for r in cases)}
    chosen={'largest_improvement':cases[0],'largest_degradation':cases[-1]}
    sexes={r['speaker_id']:r['sex'] for r in rows}
    sex_wer={c:{s:corpus_wer([r for r in asr if r['condition']==c and sexes[r['speaker_id']]==s]) for s in ('M','F')} for c in CONDITIONS}
    # Audio and raw trace inspection is a separate operation; no human-listening claim.
    result={'main_seed':2026,'metrics':metrics,'uncertainty':stats,'noise_repeats':repeats,
        'noise_repeat_summary':repeats_summary,'leave_one_speaker_out':loo,'utterance_error_changes':change,'cases':chosen,'sex_wer':sex_wer,
        'human_listening':'not_performed','formal_significance_tests':'none; descriptive intervals only',
        'fallacy_scan':{
            'simpson':'sex-stratified EER and WER values reported; overall WER remains corpus-weighted with fixed references across conditions',
            'ecological':'no individual guarantee from aggregate EER',
            'selection':'clean English 3–20 s subset only; no noisy speech/generalization claim',
            'collider':'no conditioning on model success or outcome selection; zero failures required',
            'base_rate':'EER is not identification accuracy or privacy probability',
            'regression_to_mean':'frozen same utterances; illustrative extremes are not aggregate evidence',
            'survivorship':'all 200 outputs and all 140 test references required for every seed',
            'look_elsewhere':'all three seeds and all prespecified endpoints reported; no best-seed selection',
            'forking_paths':'F0/seed/analysis plan frozen before fourth-condition results; baselines already known',
            'causality':'fourth vs VQ48 changes only F0; noVQ vs VQ48 uses two trained bundles, not pure VQ causality',
            'reverse_causality':'not an observational temporal inference; no such claim'},
        'analysis_source_sha256':digest(Path(__file__)),
        'uncertainty_source_sha256':digest(ROOT/'src/speaker_anon/uncertainty.py')}
    write_json(root/'analysis.json',result)
    np.savez_compressed(root/'bootstrap_samples.npz',**{k.replace('/','__'):np.array(v) for k,v in samples.items()})
    with (root/'four_group_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['condition','wer','oo_eer','oa_eer','aa_eer']);writer.writeheader()
        for c in CONDITIONS:
            writer.writerow({'condition':c,'wer':metrics['wer'][c]['wer'],
                'oo_eer':metrics['eer']['OO']['sex_macro_eer'] if c=='original' else '',
                'oa_eer':metrics['eer']['OA_'+c]['sex_macro_eer'] if c!='original' else '',
                'aa_eer':metrics['eer']['AA_'+c]['sex_macro_eer'] if c!='original' else ''})
    print(json.dumps({'effects':main_effects,'seeds':repeats_summary,'cases':change},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,default=ROOT/'outputs/benchmarks/f0_snr15_20261029')
    p.add_argument('--bootstrap-only',action='store_true');a=p.parse_args()
    if a.bootstrap_only:
        result=main_bootstrap(a.run_root)
        print(json.dumps({'method':result['method'],'ci95':result['ci95']},indent=2))
    else:analyze(a.run_root)
