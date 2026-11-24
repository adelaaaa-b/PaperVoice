"""Frozen, paired evaluation of the one chosen method on unseen VCTK speakers."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src')]
from speaker_anon.config import digest, write_json
from speaker_anon.metrics import eer, wer
from speaker_anon.enrollment_statistics import normalize, node_bootstrap_eer

OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'
METHODS = ('vq48', 'text_pitch_pause')
ATTACKS = ('cosine1', 'cosine5', 'score_mean5', 'center_before5')


def summary(values):
    return {'point': float(100 * values[0]),
            'ci95': (100 * np.percentile(values[1:], [2.5, 97.5])).tolist()}


def run():
    rows = json.loads((OUT / 'manifest.json').read_text())
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert len(rows) == protocol['rows'] == 256
    ids_by_sex = {sex: sorted({r['sid'] for r in rows if r['sex'] == sex}) for sex in ('F', 'M')}
    assert [len(ids_by_sex[s]) for s in ('F', 'M')] == [16, 16]
    rng = np.random.default_rng(protocol['bootstrap']['seed'])
    weights = {sex: np.vstack((np.ones(16), rng.multinomial(16, [1 / 16] * 16, size=2000)))
               for sex in ('F', 'M')}
    samples, attacker, raw, word_counts = {}, {}, {}, {}
    joint = np.hstack((weights['F'], weights['M']))
    source_errors, source_words = [], []
    for method in METHODS:
        errors, words = [], []
        for sex, ids in ids_by_sex.items():
            enroll, test = [], []
            for sid in ids:
                er, tr = [], []
                e = n = source_e = source_n = 0
                own = [r for r in rows if r['sid'] == sid]
                for row in own:
                    uid = row['uid']
                    rec = json.loads((OUT / 'audio' / uid / (method + '.json')).read_text())
                    wav = OUT / 'audio' / uid / (method + '.wav')
                    assert rec['input_sha'] == row['sha'] == digest(ROOT / row['path'])
                    assert rec['wav_sha'] == digest(wav)
                    emb = normalize(rec['embedding'])
                    (er if row['role'] == 'enroll' else tr).append(emb)
                    if row['role'] == 'test':
                        asr = json.loads((OUT / 'asr' / (uid + '_' + method + '.json')).read_text())
                        assert asr['wav_sha'] == rec['wav_sha']
                        count = wer(row['reference'], asr['hypothesis'])['wer_counts']
                        assert count == asr['wer_counts']
                        e += count['S'] + count['D'] + count['I']
                        n += count['N']
                        if method == 'text_pitch_pause':
                            src = wer(row['reference'], rec['decoded'])['wer_counts']
                            source_e += src['S'] + src['D'] + src['I']
                            source_n += src['N']
                assert len(er) == 3 and len(tr) == 5
                enroll.append(er)
                test.append(tr)
                errors.append(e)
                words.append(n)
                if method == 'text_pitch_pause':
                    source_errors.append(source_e)
                    source_words.append(source_n)
            enroll, test = np.asarray(enroll), np.asarray(test)
            gallery = normalize(enroll.mean(1))
            center = enroll.mean((0, 1))
            centered_gallery = normalize(normalize(enroll - center).mean(1))
            queries = {
                'cosine1': normalize(test),
                'cosine5': normalize(test.mean(1))[:, None, :],
                'score_mean5': test.mean(1)[:, None, :],
                'center_before5': normalize(normalize(test - center).mean(1))[:, None, :],
            }
            for attack in ATTACKS:
                scores = queries[attack] @ (centered_gallery if attack == 'center_before5' else gallery).T
                labels = np.broadcast_to(np.eye(16)[:, None, :], scores.shape)
                values = node_bootstrap_eer(scores, weights[sex])
                assert abs(values[0] - eer(scores.ravel(), labels.ravel())['eer']) < 1e-10
                key = (method, attack)
                samples[key] = samples.get(key, 0) + values / 2
                attacker[key] = attacker.get(key, 0) + np.minimum(values, 1 - values) / 2
                raw[method + '/' + attack + '/' + sex] = scores
        samples[method, 'WER'] = (joint @ errors) / (joint @ words)
        word_counts[method] = {'errors': sum(errors), 'words': sum(words)}
    samples['source_whisper', 'WER'] = (joint @ source_errors) / (joint @ source_words)
    assert sum(source_words) == word_counts['vq48']['words'] == word_counts['text_pitch_pause']['words']
    result = {'speakers': 32, 'utterances': 256, 'test_utterances': 160,
              'word_counts': word_counts, 'source_whisper_WER': summary(samples['source_whisper', 'WER']),
              'methods': {}}
    for method in METHODS:
        result['methods'][method] = {'WER': summary(samples[method, 'WER'])}
        result['methods'][method]['WER']['delta_vs_vq48'] = summary(
            samples[method, 'WER'] - samples['vq48', 'WER'])
        for attack in ATTACKS:
            result['methods'][method][attack] = {
                'raw_eer': summary(samples[method, attack]),
                'attacker_eer': summary(attacker[method, attack]),
                'attacker_delta_vs_vq48': summary(attacker[method, attack] - attacker['vq48', attack])}
    chosen = result['methods']['text_pitch_pause']
    primary = chosen['cosine5']['attacker_delta_vs_vq48']
    utility = chosen['WER']['delta_vs_vq48']
    result['decision'] = {
        'passed': bool(primary['point'] >= 2 and primary['ci95'][0] > 0
                       and utility['ci95'][1] <= 1
                       and all(chosen[k]['attacker_delta_vs_vq48']['point'] >= 0
                               for k in ('score_mean5', 'center_before5'))),
        'rule': protocol['decision']}
    np.savez_compressed(OUT / 'scores.npz', **raw)
    np.savez_compressed(OUT / 'bootstrap.npz',
        **{m + '/' + a: v for (m, a), v in samples.items()},
        **{m + '/attacker_' + a: v for (m, a), v in attacker.items()})
    write_json(OUT / 'results.json', result)
    print(json.dumps({'AA5': {m: result['methods'][m]['cosine5'] for m in METHODS},
        'WER': {m: result['methods'][m]['WER'] for m in METHODS},
        'passed': result['decision']['passed']}, indent=2))


if __name__ == '__main__':
    run()
