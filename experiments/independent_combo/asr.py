"""Evaluate both frozen outputs with the existing independent SpeechBrain ASR."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.asr_client import ASRClient
from speaker_anon.config import load_config, digest, write_json
from speaker_anon.metrics import wer

OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'
METHODS = ('vq48', 'text_pitch_pause')


def run(available_only=False):
    config = load_config()
    asr = ASRClient(config)
    ready, provenance = asr.ready()
    assert ready, provenance
    write_json(OUT / 'asr_provenance.json', provenance)
    rows = json.loads((OUT / 'manifest.json').read_text())
    tests = [r for r in rows if r['role'] == 'test']
    assert len(tests) == 160
    for index, row in enumerate(tests, 1):
        if available_only and any(not (OUT / 'audio' / row['uid'] / (method + '.json')).exists()
                                  for method in METHODS):
            continue
        for method in METHODS:
            wav = OUT / 'audio' / row['uid'] / (method + '.wav')
            source = json.loads((OUT / 'audio' / row['uid'] / (method + '.json')).read_text())
            assert source['wav_sha'] == digest(wav)
            record = OUT / 'asr' / (row['uid'] + '_' + method + '.json')
            refresh = False
            if record.exists():
                old = json.loads(record.read_text())
                assert old['wav_sha'] == source['wav_sha'] and old['reference'] == row['reference']
                refresh = old.get('evaluation_padding_samples', 0) > 0 and old.get('evaluation_subtype') != 'FLOAT'
            if not record.exists() or refresh:
                audio, rate = sf.read(wav, dtype='float32')
                assert rate == 16000 and audio.ndim == 1
                padding = max(0, 48000 - len(audio))
                if padding:
                    # The frozen ASR worker accepts 3-20 s. Pad only its input;
                    # the actual anonymized output and score stay unchanged.
                    with tempfile.TemporaryDirectory() as temp:
                        evaluation = Path(temp) / 'asr_input.wav'
                        sf.write(evaluation, np.pad(audio, (0, padding)), 16000, subtype='FLOAT')
                        hypothesis = asr.transcribe(evaluation)
                        evaluation_sha = digest(evaluation)
                else:
                    hypothesis = asr.transcribe(wav)
                    evaluation_sha = source['wav_sha']
                write_json(record, {'wav_sha': source['wav_sha'], 'reference': row['reference'],
                    'evaluation_sha': evaluation_sha, 'evaluation_padding_samples': padding,
                    'evaluation_subtype': 'FLOAT',
                    'hypothesis': hypothesis, 'wer_counts': wer(row['reference'], hypothesis)['wer_counts']})
        if index % 10 == 0:
            print('ASR', index, '/', len(tests), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--available-only', action='store_true')
    run(parser.parse_args().available_only)
