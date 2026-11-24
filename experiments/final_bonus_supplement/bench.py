"""Frozen last-round text-only ablation on the same 32 VCTK speakers."""
import json
import sys
from pathlib import Path

import torch
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments/text_resynthesis')]
from speaker_anon.anonymizer import Anonymizer
from speaker_anon.asv import ASV
from speaker_anon.audio import save_audio
from speaker_anon.config import digest, load_config, write_json
from convert import standard_reading

OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'


def run():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert digest(OLD / 'manifest.json') == protocol['source_manifest_sha256']
    assert digest(OLD / 'protocol.json') == protocol['source_protocol_sha256']
    assert digest(OLD / 'results.json') == protocol['previous_results_sha256']
    rows = json.loads((OLD / 'manifest.json').read_text())
    assert len(rows) == 256
    config = load_config()
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    anonymizer, asv = Anonymizer(config), ASV(config)
    with FileLock(str(ROOT / 'outputs/compute.lock'), timeout=180):
        for index, row in enumerate(rows, 1):
            folder = OUT / 'audio' / row['uid']
            folder.mkdir(parents=True, exist_ok=True)
            wav, record = folder / 'text_vq48.wav', folder / 'text_vq48.json'
            old_folder = OLD / 'audio' / row['uid']
            reading = old_folder / 'piper.wav'
            old_reader = json.loads((old_folder / 'piper.json').read_text())
            assert old_reader['input_sha'] == row['sha']
            assert old_reader['wav_sha'] == digest(reading)
            if record.exists():
                previous = json.loads(record.read_text())
                assert previous['input_sha'] == row['sha']
                assert previous['reading_sha'] == old_reader['wav_sha']
                assert previous['wav_sha'] == digest(wav)
                continue
            y, _, _ = anonymizer.convert(standard_reading(reading, config), 'vq48')
            save_audio(wav, y, config)
            write_json(record, {'input_sha': row['sha'], 'reading_sha': old_reader['wav_sha'],
                'wav_sha': digest(wav), 'decoded': old_reader['decoded'],
                'embedding': asv.embed(wav).tolist()})
            if index % 8 == 0:
                print('ABLATION', index, '/', len(rows), flush=True)


if __name__ == '__main__':
    run()
