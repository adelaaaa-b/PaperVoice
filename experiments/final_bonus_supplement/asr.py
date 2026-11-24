"""Evaluate frozen text-only ablation with the unchanged SpeechBrain worker."""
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
from speaker_anon.config import digest, load_config, write_json
from speaker_anon.metrics import wer

OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'


def run(available_only=False):
    config = load_config()
    asr = ASRClient(config)
    ready, provenance = asr.ready()
    assert ready, provenance
    write_json(OUT / 'asr_provenance.json', provenance)
    tests = [r for r in json.loads((OLD / 'manifest.json').read_text()) if r['role'] == 'test']
    assert len(tests) == 160
    for index, row in enumerate(tests, 1):
        folder = OUT / 'audio' / row['uid']
        source = folder / 'text_vq48.json'
        if available_only and not source.exists():
            continue
        info = json.loads(source.read_text())
        wav = folder / 'text_vq48.wav'
        assert info['wav_sha'] == digest(wav)
        dest = OUT / 'asr' / (row['uid'] + '.json')
        if dest.exists():
            previous = json.loads(dest.read_text())
            assert previous['wav_sha'] == info['wav_sha']
            assert previous['reference'] == row['reference']
            continue
        audio, sr = sf.read(wav, dtype='float32')
        assert sr == 16000 and audio.ndim == 1
        padding = max(0, 48000 - len(audio))
        if padding:
            with tempfile.TemporaryDirectory() as temp:
                evaluation = Path(temp) / 'asr_input.wav'
                sf.write(evaluation, np.pad(audio, (0, padding)), 16000, subtype='FLOAT')
                hypothesis = asr.transcribe(evaluation)
                evaluation_sha = digest(evaluation)
        else:
            hypothesis = asr.transcribe(wav)
            evaluation_sha = info['wav_sha']
        write_json(dest, {'wav_sha': info['wav_sha'], 'evaluation_sha': evaluation_sha,
            'evaluation_padding_samples': padding, 'reference': row['reference'],
            'hypothesis': hypothesis, 'wer_counts': wer(row['reference'], hypothesis)['wer_counts']})
        if index % 10 == 0:
            print('ASR ABLATION', index, '/', len(tests), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--available-only', action='store_true')
    run(parser.parse_args().available_only)
