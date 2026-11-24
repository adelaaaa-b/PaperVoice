"""Paired text-only ablation; reuse the exact earlier bootstrap draws."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src')]
from speaker_anon.config import digest, write_json
from speaker_anon.metrics import eer, wer
from speaker_anon.enrollment_statistics import normalize, node_bootstrap_eer

OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'
ATTACKS = ('cosine1', 'cosine5', 'score_mean5', 'center_before5')


def summary(values):
    return {'point': float(100 * values[0]),
            'ci95': (100 * np.percentile(values[1:], [2.5, 97.5])).tolist()}


def run():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert digest(OLD / 'manifest.json') == protocol['source_manifest_sha256']
    assert digest(OLD / 'results.json') == protocol['previous_results_sha256']
    rows = json.loads((OLD / 'manifest.json').read_text())
    old = np.load(OLD / 'bootstrap.npz')
    prior = json.loads((OLD / 'results.json').read_text())
    ids = {sex: sorted({r['sid'] for r in rows if r['sex'] == sex}) for sex in ('F', 'M')}
    assert [len(ids['F']), len(ids['M'])] == [16, 16]
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    weights = {sex: np.vstack((np.ones(16), rng.multinomial(16, [1 / 16] * 16,
                               size=protocol['bootstrap_repeats']))) for sex in ('F', 'M')}
    samples, attacker, raw, errors, words = {}, {}, {}, [], []
    for sex in ('F', 'M'):
        enrollment, tests = [], []
        for sid in ids[sex]:
            er, tr = [], []
            e = n = 0
            for row in [r for r in rows if r['sid'] == sid]:
                uid = row['uid']
                record = json.loads((OUT / 'audio' / uid / 'text_vq48.json').read_text())
                assert record['input_sha'] == row['sha']
                assert record['wav_sha'] == digest(OUT / 'audio' / uid / 'text_vq48.wav')
                (er if row['role'] == 'enroll' else tr).append(normalize(record['embedding']))
                if row['role'] == 'test':
                    transcript = json.loads((OUT / 'asr' / (uid + '.json')).read_text())
                    assert transcript['wav_sha'] == record['wav_sha']
                    counts = wer(row['reference'], transcript['hypothesis'])['wer_counts']
                    assert counts == transcript['wer_counts']
                    e += counts['S'] + counts['D'] + counts['I']
                    n += counts['N']
            assert len(er) == 3 and len(tr) == 5
            enrollment.append(er)
            tests.append(tr)
            errors.append(e)
            words.append(n)
        enrollment, tests = np.asarray(enrollment), np.asarray(tests)
        gallery = normalize(enrollment.mean(1))
        center = enrollment.mean((0, 1))
        centered_gallery = normalize(normalize(enrollment - center).mean(1))
        queries = {
            'cosine1': normalize(tests),
            'cosine5': normalize(tests.mean(1))[:, None, :],
            'score_mean5': tests.mean(1)[:, None, :],
            'center_before5': normalize(normalize(tests - center).mean(1))[:, None, :],
        }
        for attack in ATTACKS:
            matrix = queries[attack] @ (centered_gallery if attack == 'center_before5' else gallery).T
            labels = np.broadcast_to(np.eye(16)[:, None, :], matrix.shape)
            values = node_bootstrap_eer(matrix, weights[sex])
            assert abs(values[0] - eer(matrix.ravel(), labels.ravel())['eer']) < 1e-10
            samples[attack] = samples.get(attack, 0) + values / 2
            attacker[attack] = attacker.get(attack, 0) + np.minimum(values, 1 - values) / 2
            raw[attack + '/' + sex] = matrix
    joint = np.hstack((weights['F'], weights['M']))
    samples['WER'] = (joint @ errors) / (joint @ words)
    assert sum(words) == 2541
    result = {'status': protocol['status'], 'speakers': 32, 'test_utterances': 160,
        'word_counts': {'errors': sum(errors), 'words': sum(words)}, 'methods': {}}
    for method in ('vq48', 'text_vq48', 'text_pitch_pause'):
        source = old if method != 'text_vq48' else None
        result['methods'][method] = {}
        for metric in ATTACKS + ('WER',):
            key = method + '/' + metric
            values = source[key] if source is not None else samples[metric]
            item = {'raw_eer' if metric != 'WER' else 'WER': summary(values)}
            if metric != 'WER':
                adjusted = source[method + '/attacker_' + metric] if source is not None else attacker[metric]
                item['attacker_eer'] = summary(adjusted)
            result['methods'][method][metric] = item
            if source is not None:
                previous = prior['methods'][method][metric]
                field = 'WER' if metric == 'WER' else 'attacker_eer'
                old_point = previous['point'] if metric == 'WER' else previous[field]['point']
                assert abs(item[field]['point'] - old_point) < 1e-10
    for metric in ATTACKS + ('WER',):
        key = 'attacker_' + metric if metric != 'WER' else metric
        value = attacker[metric] if metric != 'WER' else samples[metric]
        result['methods']['text_vq48'][metric]['delta_vs_vq48'] = summary(value - old['vq48/' + key])
        result['methods']['text_pitch_pause'][metric]['delta_vs_text_vq48'] = summary(
            old['text_pitch_pause/' + key] - value)
    np.savez_compressed(OUT / 'scores.npz', **raw)
    np.savez_compressed(OUT / 'bootstrap.npz',
        **{metric: values for metric, values in samples.items()},
        **{'attacker_' + metric: values for metric, values in attacker.items()})
    write_json(OUT / 'results.json', result)
    print(json.dumps({'WER': {m: v['WER'] for m, v in result['methods'].items()},
        'AA5': {m: v['cosine5'] for m, v in result['methods'].items()}}, indent=2))


if __name__ == '__main__':
    run()
