"""Check frozen sources, paired outputs, transcripts and recording separation."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import digest, write_json
from speaker_anon.metrics import wer

OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'
METHODS = ('vq48', 'text_pitch_pause')


def run():
    rows = json.loads((OUT / 'manifest.json').read_text())
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert len(rows) == protocol['rows'] == 256
    assert len({r['uid'] for r in rows}) == 256
    candidate_by_uid = {r['uid']: r for r in json.loads((OUT / 'candidates.json').read_text())}
    assert len(candidate_by_uid) == 512
    seen = set()
    roles = Counter()
    total_wavs = total_asr = 0
    for row in rows:
        source = ROOT / row['path']
        assert digest(source) == row['sha']
        assert 3 <= sf.info(source).duration <= 20
        for component in row['components']:
            assert component['uid'] not in seen
            seen.add(component['uid'])
            assert digest(ROOT / 'data/VCTK/independent_combo_20261120' /
                          (component['uid'] + '.flac')) == component['sha']
            assert candidate_by_uid[component['uid']]['sid'] == row['sid']
            assert candidate_by_uid[component['uid']]['text_id'] == component['text_id']
        assert row['reference'] == ' '.join(candidate_by_uid[c['uid']]['reference'].strip()
                                            for c in row['components'])
        roles[row['sex'], row['role']] += 1
        for method in METHODS:
            folder = OUT / 'audio' / row['uid']
            rec = json.loads((folder / (method + '.json')).read_text())
            wav = folder / (method + '.wav')
            assert rec['input_sha'] == row['sha'] and rec['wav_sha'] == digest(wav)
            audio, rate = sf.read(wav, dtype='float32')
            assert rate == 16000 and audio.ndim == 1 and np.isfinite(audio).all()
            assert len(audio) >= 1600
            assert len(rec['embedding']) > 100
            total_wavs += 1
            if method == 'text_pitch_pause':
                assert rec['reading_sha'] == digest(folder / 'piper.wav')
                assert rec['pitched_sha'] == digest(folder / 'pitched.wav')
                assert rec['decoded']
            if row['role'] == 'test':
                asr = json.loads((OUT / 'asr' / (row['uid'] + '_' + method + '.json')).read_text())
                assert asr['wav_sha'] == rec['wav_sha']
                assert asr['reference'] == row['reference']
                assert asr['wer_counts'] == wer(row['reference'], asr['hypothesis'])['wer_counts']
                total_asr += 1
    assert len(seen) == 512
    assert roles == Counter({('F', 'enroll'): 48, ('F', 'test'): 80,
                             ('M', 'enroll'): 48, ('M', 'test'): 80})
    assert total_wavs == 512 and total_asr == 320
    result = {'source_speakers': 32, 'source_clips': 512, 'source_composites': 256,
              'waveforms': total_wavs, 'test_transcripts': total_asr,
              'manifest_sha256': digest(OUT / 'manifest.json'),
              'protocol_sha256': digest(OUT / 'protocol.json')}
    write_json(OUT / 'audit.json', result)
    print(result)


if __name__ == '__main__':
    run()
