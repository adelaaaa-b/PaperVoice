"""Check last-round provenance, coverage and no missing ablation outputs."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import digest, write_json
from speaker_anon.metrics import wer

OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'


def run():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert digest(OLD / 'manifest.json') == protocol['source_manifest_sha256']
    assert digest(OLD / 'protocol.json') == protocol['source_protocol_sha256']
    assert digest(OLD / 'results.json') == protocol['previous_results_sha256']
    hashes = json.loads((OUT / 'code_hashes.json').read_text())
    assert all(digest(ROOT / path) == expected for path, expected in hashes.items())
    rows = json.loads((OLD / 'manifest.json').read_text())
    assert len(rows) == 256 and len({r['uid'] for r in rows}) == 256
    asr_count = padded = 0
    for row in rows:
        uid = row['uid']
        source = ROOT / row['path']
        assert digest(source) == row['sha']
        old_folder = OLD / 'audio' / uid
        piper = json.loads((old_folder / 'piper.json').read_text())
        assert piper['input_sha'] == row['sha']
        assert piper['wav_sha'] == digest(old_folder / 'piper.wav')
        folder = OUT / 'audio' / uid
        wav = folder / 'text_vq48.wav'
        record = json.loads((folder / 'text_vq48.json').read_text())
        assert record['input_sha'] == row['sha']
        assert record['reading_sha'] == piper['wav_sha']
        assert record['wav_sha'] == digest(wav)
        assert record['decoded'] == piper['decoded']
        audio, rate = sf.read(wav, dtype='float32')
        assert rate == 16000 and audio.ndim == 1 and np.isfinite(audio).all()
        assert len(audio) >= 1600 and len(record['embedding']) > 100
        if row['role'] == 'test':
            transcript = json.loads((OUT / 'asr' / (uid + '.json')).read_text())
            assert transcript['wav_sha'] == record['wav_sha']
            assert transcript['reference'] == row['reference']
            assert transcript['wer_counts'] == wer(row['reference'], transcript['hypothesis'])['wer_counts']
            pad = transcript['evaluation_padding_samples']
            assert pad == max(0, 48000 - len(audio))
            padded += pad > 0
            asr_count += 1
    assert asr_count == 160
    result = {'source_speakers': 32, 'source_inputs': 256,
              'new_waveforms': 256, 'new_test_transcripts': asr_count,
              'asr_only_padded_transcripts': padded,
              'source_manifest_sha256': protocol['source_manifest_sha256'],
              'code_hashes_checked': len(hashes)}
    write_json(OUT / 'audit.json', result)
    print(result)


if __name__ == '__main__':
    run()
