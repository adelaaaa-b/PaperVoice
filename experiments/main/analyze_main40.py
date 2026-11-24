"""Read-only inference evidence audit, paired statistics and Chinese course report."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from speaker_anon.config import digest,write_json
from speaker_anon.dataset import read_manifest,validate_manifest
from speaker_anon.config import load_config
from speaker_anon.evidence import validate_coverage,trial_key
from speaker_anon.metrics import wer,corpus_wer,eer
from speaker_anon.f0_noise import ALGORITHM,utterance_seed
from speaker_anon.main_statistics import paired_statistics
from run_main40 import OUT,OLD,OLD_F0,SEEDS,CONDITIONS,CONDITION,ALL_PROTOCOLS,jsonl,inventory

def audit():
    plan=json.loads((OUT/'frozen_plan.json').read_text());rows=read_manifest(OUT/'manifest.csv')
    assert digest(OUT/'manifest.csv')==plan['manifest_sha256']
    validate_manifest(rows,load_config());assert Counter({r['speaker_id']:r['sex'] for r in rows}.values())=={'M':20,'F':20}
    old=read_manifest(OLD/'manifest.csv');assert {r['utterance_id']:r for r in old}=={r['utterance_id']:r for r in rows if r['speaker_id'] in {x['speaker_id'] for x in old}}
    assert json.loads((OUT/'old_artifact_inventory.json').read_text())=={'baseline':inventory(OLD),'f0':inventory(OLD_F0)}
    assert json.loads((OUT/'reuse_verification.json').read_text())['passed']
    for source in [OUT/'new20_baseline']+[OUT/f'new20_f0/seed_{s}' for s in SEEDS]:
        assert not json.loads((source/'failure_report.json').read_text())
    # Verify baseline outputs, including newly preprocessed signals, before statistical aggregation.
    base_audio=0
    for base in (OLD,OUT/'new20_baseline'):
        for r in read_manifest(base/'manifest.csv'):
            for c in ('original','no_vq','vq48'):
                y,sr=sf.read(base/f"audio/{c}/{r['utterance_id']}.wav",dtype='float32')
                assert sr==16000 and y.ndim==1 and np.isfinite(y).all()
                assert len(y)==round(float(r['seconds'])*16000)
                if c!='original':
                    t=json.loads((base/f"traces/{c}/{r['utterance_id']}.json").read_text())
                    assert len(y)==t['audio']['samples'] and float(abs(y).max())==t['audio']['peak']
                base_audio+=1
    result={'passed':True,'baseline_audio_verified':base_audio,'old_artifacts_unchanged':True,'seeds':{}};all_rng=[]
    source={r['utterance_id']:r for r in rows}
    first_asr=None;first_emb=None;first_base_scores=None
    for seed in SEEDS:
        run=OUT/f'seed_{seed}';asr=jsonl(run/'asr_results.jsonl');scores=read_manifest(run/'scores.csv');trials=read_manifest(run/'trials.csv')
        assert read_manifest(run/'manifest.csv')==rows
        validate_coverage(rows,asr,scores,trials,CONDITIONS,ALL_PROTOCOLS)
        for r in asr:
            assert r['reference_text']==source[r['utterance_id']]['reference_text']
            assert r['speaker_id']==source[r['utterance_id']]['speaker_id'] and not r['errors']
            v=wer(r['reference_text'],r['transcript']);assert v['wer_counts']==r['wer_counts'] and v['wer']==r['wer']
        emb=np.load(run/'embeddings.npz',allow_pickle=False)
        assert set(emb.files)=={f"{c}__{r['utterance_id']}" for c in CONDITIONS for r in rows}
        assert all(np.isfinite(emb[k]).all() and abs(np.linalg.norm(emb[k])-1)<1e-5 for k in emb.files)
        templates={}
        for c in CONDITIONS:
            for sid in {r['speaker_id'] for r in rows}:
                vs=[np.array(emb[f"{c}__{r['utterance_id']}"],dtype=float) for r in rows if r['role']=='enroll' and r['speaker_id']==sid]
                avg=np.mean([v/np.linalg.norm(v) for v in vs],axis=0);templates[c,sid]=avg/np.linalg.norm(avg)
        error=max(abs(float(templates[s['enroll_condition'],s['enroll_speaker_id']]@emb[s['test_condition']+'__'+s['test_utterance_id']])-float(s['score'])) for s in scores)
        assert error<1e-6
        metrics=json.loads((run/'metrics.json').read_text())
        for c in CONDITIONS:assert corpus_wer([r for r in asr if r['condition']==c])==metrics['wer'][c]
        for p,_,_ in ALL_PROTOCOLS:
            es=[]
            for sex in ('M','F'):
                rs=[r for r in scores if r['protocol']==p and r['sex']==sex];e=eer([float(r['score']) for r in rs],[int(r['label']) for r in rs])
                assert e==metrics['eer'][p][sex];es.append(e['eer'])
            assert float(np.mean(es))==metrics['eer'][p]['sex_macro_eer']
        baseline_asr=[r for r in asr if r['condition']!=CONDITION]
        base_emb={k:emb[k] for k in emb.files if not k.startswith(CONDITION+'__')}
        base_scores=[r for r in scores if CONDITION not in r['protocol']]
        if first_asr is None:first_asr,first_emb,first_base_scores=baseline_asr,base_emb,base_scores
        else:
            assert baseline_asr==first_asr and base_scores==first_base_scores
            assert all(np.array_equal(v,first_emb[k]) for k,v in base_emb.items())
        audio=read_manifest(run/'audio_manifest.csv');assert len(audio)==400 and {r['utterance_id'] for r in audio}==set(source)
        observed=[];degenerate=0
        for r in audio:
            p=run/r['path'];assert digest(p)==r['sha256'];y,sr=sf.read(p,dtype='float32')
            assert sr==16000 and y.ndim==1 and len(y)==int(r['samples'])==round(float(source[r['utterance_id']]['seconds'])*16000) and np.isfinite(y).all()
            t=json.loads((run/'traces'/(r['utterance_id']+'.json')).read_text())['trace']['f0_perturbation']
            assert t['algorithm']==ALGORITHM and t['enabled'] and t['target_snr_db']==15
            assert t['rng_seed']==utterance_seed(seed,r['utterance_id']);all_rng.append(t['rng_seed'])
            clean=np.array(t['normalized_f0']);noisy=np.array(t['noisy_normalized_f0']);mask=np.array(t['voiced_mask'],bool)
            assert np.array_equal(clean[~mask],noisy[~mask]) and np.all(clean[~mask]==0) and np.isfinite(noisy).all()
            assert abs(t['noise_variance']-t['signal_power']/10**1.5)<1e-12
            if t['observed_snr_db'] is not None:
                snr=10*np.log10(np.mean(clean[mask]**2)/np.mean((noisy[mask]-clean[mask])**2));assert abs(snr-t['observed_snr_db'])<1e-5;observed.append(snr)
            degenerate+=int(t['degenerate'])
        result['seeds'][str(seed)]={'asr_recounted':len(asr),'embeddings':len(emb.files),'trials_recomputed':len(scores),'maximum_score_error_float64':error,'f0_audio_verified':400,'observed_snr_mean':float(np.mean(observed)),'observed_snr_min':float(min(observed)),'observed_snr_max':float(max(observed)),'degenerate':degenerate}
    assert len(all_rng)==len(set(all_rng))==1200
    result['unique_utterance_noise_seeds']=1200
    write_json(OUT/'final_verification.json',result);return result

def cohort_points(sids):
    output=[]
    for seed in SEEDS:
        run=OUT/f'seed_{seed}';asr=[r for r in jsonl(run/'asr_results.jsonl') if r['speaker_id'] in sids]
        scores=[r for r in read_manifest(run/'scores.csv') if r['test_speaker_id'] in sids and r['enroll_speaker_id'] in sids]
        values={c:{'WER':corpus_wer([r for r in asr if r['condition']==c])['wer']} for c in CONDITIONS}
        for c in CONDITIONS:
            for prefix in ('OA','AA'):
                p='OO' if c=='original' else prefix+'_'+c
                values[c][prefix+'_EER']=float(np.mean([eer([float(r['score']) for r in scores if r['protocol']==p and r['sex']==s],[int(r['label']) for r in scores if r['protocol']==p and r['sex']==s])['eer'] for s in ('M','F')]))
        output.append(values)
    return {**{c:output[0][c] for c in CONDITIONS[:3]},'f0_mean':{k:float(np.mean([r[CONDITION][k] for r in output])) for k in ('WER','OA_EER','AA_EER')}}

def analyze():
    verify=audit();rows=read_manifest(OUT/'manifest.csv');conditions=list(CONDITIONS[:3]);protocols=list(ALL_PROTOCOLS[:5]);records=[];scores=[];f0=[]
    signatures={}
    for seed in SEEDS:
        run=OUT/f'seed_{seed}';name=f'f0_{seed}';f0.append(name);conditions.append(name)
        for fn in ('manifest.csv','scores.csv','asr_results.jsonl'):signatures[f'{seed}/{fn}']=digest(run/fn)
        for r in jsonl(run/'asr_results.jsonl'):
            if r['condition']==CONDITION:records.append({**r,'condition':name})
            elif seed==2026:records.append(r)
        for r in read_manifest(run/'scores.csv'):
            if CONDITION in r['protocol']:scores.append({**r,'protocol':r['protocol'].replace(CONDITION,name)})
            elif seed==2026:scores.append(r)
        protocols.extend([(p+'_'+name,'original' if p=='OA' else name,name) for p in ('OA','AA')])
    assert len(records)==1680 and len(scores)==61600
    def progress(done,total):write_json(OUT/'analysis_progress.json',{'stage':'paired_bootstrap','done':done,'total':total})
    stats,samples=paired_statistics(rows,records,scores,conditions,protocols,f0,progress=progress)
    assert stats['replicates']==2000
    for seed in SEEDS:
        m=json.loads((OUT/f'seed_{seed}/metrics.json').read_text())
        for c in CONDITIONS:
            name=f'f0_{seed}' if c==CONDITION else c
            assert abs(stats['estimates'][f'all/WER/{name}']['estimate']-m['wer'][c]['wer'])<1e-12
            for p in ('OA','AA'):
                key='OO' if c=='original' else p+'_'+name
                original='OO' if c=='original' else p+'_'+c
                assert abs(stats['estimates'][f'all/EER/{key}']['estimate']-m['eer'][original]['sex_macro_eer'])<1e-12
    write_json(OUT/'statistics.json',stats)
    np.savez_compressed(OUT/'bootstrap_samples.npz',**{k.replace('/','__'):v for k,v in samples.items()})
    old_sids={r['speaker_id'] for r in read_manifest(OLD/'manifest.csv')};new_sids={r['speaker_id'] for r in rows}-old_sids
    cohorts={'old20':cohort_points(old_sids),'new20':cohort_points(new_sids)}
    write_json(OUT/'cohort_results.json',cohorts)
    # Paired test-utterance error changes; do not claim a human listening assessment.
    cases=[];base={(r['condition'],r['utterance_id']):r for r in records}
    for r in rows:
        if r['role']!='test':continue
        uid=r['utterance_id'];v=base['vq48',uid];noisy=[base[c,uid] for c in f0]
        errors=lambda a:sum(a['wer_counts'][k] for k in ('S','D','I'))
        cases.append({'utterance_id':uid,'speaker_id':r['speaker_id'],'reference':r['reference_text'],'vq48_transcript':v['transcript'],'f0_transcripts':{str(s):a['transcript'] for s,a in zip(SEEDS,noisy)},'vq48_errors':errors(v),'f0_seed_errors':[errors(a) for a in noisy],'mean_extra_errors':float(np.mean([errors(a) for a in noisy])-errors(v))})
    cases.sort(key=lambda r:(r['mean_extra_errors'],r['utterance_id']))
    write_json(OUT/'cases.json',{'all_cases':cases,'extremes_are_illustrative_not_representative':True,'human_listening':'not_performed'})
    signatures['statistics_code']=digest(ROOT/'src/speaker_anon/main_statistics.py');signatures['analysis_code']=digest(Path(__file__))
    write_json(OUT/'analysis_provenance.json',signatures)
    report(stats,verify,cohorts,cases,rows)
    write_json(OUT/'analysis_progress.json',{'stage':'complete'})

def report(stats,verify,cohorts,cases,rows):
    est=stats['estimates'];comp=stats['comparisons'];pct=lambda x:f'{x*100:.2f}'
    labels={'original':'原始语音','no_vq':'无 VQ','vq48':'VQ48','f0_2026':'VQ48＋F0（2026）','f0_2027':'VQ48＋F0（2027）','f0_2028':'VQ48＋F0（2028）','f0_mean':'VQ48＋F0（三种子均值）'}
    lines=['# N015：40 人四组主实验报告','','## 实验记录','',
        '- 日期：2026-10-29；使用作者预训练模型；无新增训练。',
        '- 模式：本地 CPU 推理＋冻结公开评价器；已完成运行、证据重算与统计分析。',
        '- 40 人（男 20、女 20），每人 3 注册＋7 测试；共 400 条，WER 使用同一批 280 条测试语音。',
        '- 已知历史 20 人结果后扩展样本；旧样本不变，新增样本在推理前冻结。完整 40 人不是独立确认集。',
        '- 目标身份固定 6081；16 kHz 单声道；输入时长 3–20 秒；不改变模型或选择最优种子。','',
        '## 方法与论文边界','',
        '内容提取／VQ＋F0＋目标说话人条件＋HiFi-GAN。F0 使用作者发布模型的逐句归一化，并在有声帧上添加期望 SNR=15 dB 的独立高斯噪声，种子固定 2026、2027、2028；保持无声帧为零。',
        '论文描述目标说话人 F0 均值／标准差匹配；当前公开模型的归一化不同。评价器为冻结公开 ASR/ASV，没有在匿名数据上重新训练匹配攻击者。因此本报告是受控复现实验，不是原论文表格的逐项等价复现。',
        '[原论文](https://www.isca-archive.org/interspeech_2022/pierre22_interspeech.pdf)；[作者代码](https://github.com/deep-privacy/SA-toolkit)。','',
        '## 数据和协议','',
        f"- Manifest SHA256：`{digest(OUT/'manifest.csv')}`。",
        f"- 总时长 {sum(float(r['seconds']) for r in rows)/60:.2f} 分钟；跨章节注册／测试 {len({r['speaker_id'] for r in rows if r['chapter_rule']=='enroll_and_test_chapters_disjoint'})} 人，其余人仅保证录音不重叠。",
        '- 注册模板：3 条语音的单位声纹向量平均后再归一化；余弦相似度；只建立同性别配对。',
        '- OO＝原始注册／原始测试；OA＝原始注册／匿名测试；AA＝匿名注册／匿名测试。AA 仍使用冻结 ASV，不代表训练过的知情攻击者。',
        '- 每个协议 280 个同人配对＋5320 个异人配对；每个种子的七个协议共 39200 个分数。跨旧／新增说话人的异人配对全部重新计算。',
        '- WER 为总错误词数／总参考词数；总体 EER 为男、女 EER 的算术平均。所有结果均为百分数。','']
    for sex,title in [('all','总体结果'),('M','男性分项'),('F','女性分项')]:
        lines += ['## '+title,'','| 条件 | WER ↓ | OO EER | OA EER ↑ | AA EER ↑ |','|---|---:|---:|---:|---:|']
        for c,label in labels.items():
            w=pct(est[f'{sex}/WER/{c}']['estimate'])
            if c=='original':values=[pct(est[f'{sex}/EER/OO']['estimate']),'—','—']
            else:values=['—',pct(est[f'{sex}/EER/OA_{c}']['estimate']),pct(est[f'{sex}/EER/AA_{c}']['estimate'])]
            lines.append('| '+' | '.join([label,w,*values])+' |')
        lines.append('')
    lines += ['## 主要配对比较：三种子平均 F0 − VQ48','','差值单位为百分点。WER 为负表示内容识别损失减小；EER 为正表示该评价器下更难验证身份。','','| 分组 | 指标 | 差值 | 95% 配对置信区间 |','|---|---|---:|---:|']
    for sex,title in [('all','总体'),('M','男性'),('F','女性')]:
        for endpoint in ('WER','OA_EER','AA_EER'):
            r=comp[f'{sex}/f0_mean_minus_vq48/{endpoint}'];lo,hi=r['ci95']
            lines.append(f"| {title} | {endpoint} | {pct(r['difference'])} | [{pct(lo)}, {pct(hi)}] |")
    lines += ['','按性别分层、按测试说话人整组重采样 2000 次（seed=104729），所有条件和种子同步使用同一组权重。每次分别计算三个种子的指标再平均，未混合三个种子的试验分数，也未将种子视为新增说话人。',
        '区间条件于固定注册集合和三个已实现噪声种子，不涵盖新注册人群、其他场景或完整噪声随机性的变化。未做确认性显著性检验；分项及多个比较的区间未经多重比较校正。','',
        '## 其他预定比较','','| 比较 | 指标 | 总体差值（百分点） | 95% 配对区间 |','|---|---|---:|---:|']
    for a,b in [('no_vq','original'),('vq48','no_vq')]:
        for endpoint in ('WER','OA_EER','AA_EER'):
            r=comp[f'all/{a}_minus_{b}/{endpoint}'];lo,hi=r['ci95'];lines.append(f"| {a} − {b} | {endpoint} | {pct(r['difference'])} | [{pct(lo)}, {pct(hi)}] |")
    lines += ['','全部种子及男女分项的估计值、区间、配对差值见 `statistics.json`。','',
        '## 旧／新增说话人分开报告','','这里分别只使用各自 20 人的注册和测试集合；异人比较集合与完整 40 人不同，不能直接取平均得到 40 人 EER。','','| 样本 | 条件 | WER | OA/OO EER | AA/OO EER |','|---|---|---:|---:|---:|']
    for cohort,title in [('old20','历史20人'),('new20','新增20人')]:
        for c,m in cohorts[cohort].items():lines.append('| '+' | '.join([title,labels[c],pct(m['WER']),pct(m['OA_EER']),pct(m['AA_EER'])])+' |')
    lines += ['','## 结果解释','']
    for endpoint in ('WER','OA_EER','AA_EER'):
        r=comp[f'all/f0_mean_minus_vq48/{endpoint}'];lo,hi=r['ci95']
        conclusion='区间包含零，当前数据不能确定改善方向。' if lo<=0<=hi else '区间未包含零；该结果仅适用于当前固定评价器与协议，不能直接推广为实际隐私保证。'
        lines.append(f"- {endpoint}：差值 {pct(r['difference'])} 个百分点，{conclusion}")
    lines += ['- EER 接近 50% 只表示当前评价器的区分能力较弱；不能据此认定身份不可能被识别。',
        '- 无 VQ 与 VQ48 使用两个已训练模型包，该比较不能把所有差异都单独归因于 VQ。',
        '- 英文干净朗读语音的结果不能直接推广到中文、访谈、噪声场景或长期多段语音攻击。','',
        '## 案例与运行证据','',
        f"- 280 条测试语音中，F0 三种子平均错误词数相对 VQ48：减少 {sum(c['mean_extra_errors']<0 for c in cases)} 条、不变 {sum(c['mean_extra_errors']==0 for c in cases)} 条、增加 {sum(c['mean_extra_errors']>0 for c in cases)} 条。",
        f"- 平均错误词数减少最多的案例：`{cases[0]['utterance_id']}`；增加最多：`{cases[-1]['utterance_id']}`。这些是按结果选取的说明性极端案例，不能代表整体。",
        '- 全部案例的参考文本、各条件识别文本和错误数保存在 `cases.json`；未执行人工听感／MOS 评价。',
        '- 新增正式推理：1000 次匿名转换（无 VQ 200、VQ48 200、F0 600）、840 次 ASR、1200 次 ASV。另有波形／评价器重放控制，不计入样本规模。',
        '- 旧 20 人全部结果与文件保持不变；复用前检查权重、依赖、评价器、输入处理及推理源码，并通过实际波形重放。',
        '- 原始／基础模型音频验证 1200 份，F0 音频验证 1200 份；每个种子重算 1120 条 ASR 记录、1600 个嵌入及 39200 个验证分数。',
        '- 推理、统计和验证状态分别记录，不以进程结束代替数据完整性验证。','',
        '## 统计解释检查','',
        '已检查 11 类风险：男女汇总差异、群体到个人的错误推断、样本选择、按成功筛选、EER与身份识别概率混淆、极端案例回归均值、遗漏失败、挑选种子或指标、事后改方案、混淆模型包与单模块因果、反向因果。无失败样本被删除；所有预定种子均报告。','',
        '## 文件与复核','',
        '- 数据、计划、执行日志与全部中间结果：`outputs/benchmarks/main40_20261029/`。',
        '- `frozen_plan.json`、`manifest.csv`、`reuse_verification.json`：冻结规则、数据和复用检查。',
        '- `seed_2026/`、`seed_2027/`、`seed_2028/`：40 人完整评分和 F0 输出。',
        '- `statistics.json`、`bootstrap_samples.npz`：总体／分性别结果、配对差值和重采样记录。',
        '- `final_verification.json`：独立重算、音频哈希、噪声种子与无声帧检查。',
        '- `cohort_results.json`、`cases.json`、`analysis_provenance.json`：分队列、案例和分析源码哈希。','',
        '复核命令（只读取推理证据并重算，不重跑模型）：','',
        '```bash','.venv-core/bin/python experiments/main/analyze_main40.py --verify-only','```','',
        '本次不包含：华为云部署、前端接入、新模型训练、多条语音累积身份泄露加分实验。']
    path=ROOT/'reports/MAIN40_EXPERIMENT_REPORT.md';path.write_text('\n'.join(lines)+'\n')
    write_json(OUT/'report_manifest.json',{'report':str(path.relative_to(ROOT)),'sha256':digest(path),'statistics_sha256':digest(OUT/'statistics.json'),'verification_sha256':digest(OUT/'final_verification.json')})
    print(json.dumps({'report':str(path),'primary':{k:v for k,v in comp.items() if k.startswith('all/f0_mean_minus_vq48')}},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if a.verify_only:print(json.dumps(audit(),indent=2))
    else:analyze()
