"""Make a fixed-sample, offline audio and transcript review page."""
import html
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.config import write_json

OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'
REPORT = ROOT / 'experiments/cases/bonus/generated'
METHODS = ('vq48', 'text_vq48', 'text_pitch_pause')
LABELS = {'vq48': '原VQ48', 'text_vq48': '仅文字重合成＋VQ48',
          'text_pitch_pause': '文字重合成＋音高＋停顿'}


def audio_href(relative):
    return html.escape(os.path.relpath(ROOT / relative, REPORT), quote=True)


def audio_path(uid, method, source):
    if source:
        return source
    folder = OLD if method != 'text_vq48' else OUT
    return str((folder / 'audio' / uid / (method + '.wav')).relative_to(ROOT))


def transcript(uid, method):
    path = (OLD / 'asr' / (uid + '_' + method + '.json') if method != 'text_vq48'
            else OUT / 'asr' / (uid + '.json'))
    return json.loads(path.read_text())['hypothesis']


def run():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    rows = json.loads((OLD / 'manifest.json').read_text())
    old_scores = np.load(OLD / 'scores.npz')
    new_scores = np.load(OUT / 'scores.npz')
    chosen = {sid for group in protocol['case_ids'].values() for sid in group}
    assert len(chosen) == 4
    data = []
    for sex in ('F', 'M'):
        ids = sorted({r['sid'] for r in rows if r['sex'] == sex})
        for sid in protocol['case_ids'][sex]:
            owner = ids.index(sid)
            tests = [r for r in rows if r['sid'] == sid and r['role'] == 'test']
            assert len(tests) == 5
            conditions = {}
            for method in METHODS:
                pool = old_scores if method != 'text_vq48' else new_scores
                key = method + '/' if method != 'text_vq48' else ''
                single = pool[key + 'cosine1/' + sex][owner]
                pooled = pool[key + 'cosine5/' + sex][owner, 0]
                margin = float(pooled[owner] - np.max(np.delete(pooled, owner)))
                hits = int(sum(np.argmax(query) == owner for query in single))
                conditions[method] = {'pooled_target_margin': margin,
                                      'single_top1_hits_of_5': hits}
            clips = []
            for row in tests:
                clips.append({'uid': row['uid'], 'reference': row['reference'],
                              'source': row['path'],
                              'outputs': {method: {'audio': audio_path(row['uid'], method, None),
                                                   'asr': transcript(row['uid'], method)}
                                          for method in METHODS}})
            data.append({'speaker': sid, 'sex': sex, 'attack_diagnostic': conditions,
                         'clips': clips})
    payload = {'selection': protocol['case_selection'], 'case_ids': protocol['case_ids'],
               'note': 'Fixed cases, not selected by performance. Top1 and margins use original cosine polarity; they are not EER.',
               'cases': data}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / 'cases.json', payload)
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>N015多段匿名语音固定案例</title>',
             '<style>body{font:16px/1.55 system-ui,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#17212c}header{border-bottom:2px solid #dbe3eb;margin-bottom:1rem}section{padding:1rem 0;border-bottom:1px solid #dbe3eb}details{margin:.7rem 0;padding:.6rem;border:1px solid #dbe3eb;border-radius:8px}summary{cursor:pointer;font-weight:600}audio{width:100%;max-width:500px}table{border-collapse:collapse}th,td{border:1px solid #dbe3eb;padding:.4rem .7rem;text-align:left}small{color:#526272}.clip{display:grid;grid-template-columns:1fr 1fr;gap:1rem}@media(max-width:720px){.clip{display:block}}</style>',
             '<header><h1>N015多段匿名语音固定案例</h1><p>VCTK公开朗读片段两两连接，模拟同一匿名账号多次发布语音；不是真实访谈。按实验前冻结的ID哈希选取女2人、男2人；每人展示5条测试语音。页面离线使用本地音频。试听用于案例理解，不构成人工听感评分。</p><p><small>下表的Top1和分数差采用原始余弦方向，只是单个说话人的诊断；总体隐私结论以完整队列的EER及配对区间为准。</small></p></header>']
    for case in data:
        parts.append(f'<section><h2>说话人 {html.escape(case["speaker"])}（{case["sex"]}）</h2><table><tr><th>方案</th><th>单段Top1 / 5</th><th>五段聚合目标分数优势</th></tr>')
        for method in METHODS:
            diagnostic = case['attack_diagnostic'][method]
            parts.append(f'<tr><td>{html.escape(LABELS[method])}</td><td>{diagnostic["single_top1_hits_of_5"]}/5</td><td>{diagnostic["pooled_target_margin"]:+.4f}</td></tr>')
        parts.append('</table>')
        for index, clip in enumerate(case['clips'], 1):
            parts.append(f'<details><summary>第{index}段 · {html.escape(clip["uid"])}</summary><p>参考文字：{html.escape(clip["reference"])}</p><div class="clip"><div><b>原音</b><br><audio controls preload="none" src="{audio_href(clip["source"])}"></audio></div>')
            for method in METHODS:
                output = clip['outputs'][method]
                parts.append(f'<div><b>{html.escape(LABELS[method])}</b><br><audio controls preload="none" src="{audio_href(output["audio"])}"></audio><br><small>ASR：{html.escape(output["asr"])}</small></div>')
            parts.append('</div></details>')
        parts.append('</section>')
    parts.append('</html>')
    (REPORT / 'cases.html').write_text(''.join(parts))
    print('CASES', len(data), sum(len(x['clips']) for x in data), flush=True)


if __name__ == '__main__':
    run()
