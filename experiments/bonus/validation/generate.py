"""Run the frozen VQ48 and combination method on new VCTK speakers."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments/bonus/resynthesis')]
from core.audio import preprocess, save_audio
from core.anonymizer import Anonymizer
from core.asv import ASV
from core.config import load_config, digest, write_json
from convert import standard_reading


def load_method(name, path, attribute):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, attribute)


PitchTemplate = load_method('frozen_pitch', ROOT / 'experiments/bonus/pitch.py', 'PitchTemplate')
compress = load_method('frozen_pause', ROOT / 'experiments/bonus/pauses.py', 'compress')
OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'


def valid(record, wav, source_sha):
    if not record.exists():
        return False
    old = json.loads(record.read_text())
    assert old['input_sha'] == source_sha and old['wav_sha'] == digest(wav)
    return True


def run():
    rows = json.loads((OUT / 'manifest.json').read_text())
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert len(rows) == protocol['rows'] == 256
    provenance = json.loads((OUT / 'method_provenance.json').read_text())
    for path, expected in provenance.items():
        assert digest(ROOT / path) == expected, path
    config = load_config()
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    anon, asv = Anonymizer(config), ASV(config)
    command = [str(ROOT / '.venv-resynthesis/bin/python'),
               str(ROOT / 'experiments/bonus/resynthesis/batch_reader.py')]
    with FileLock(str(ROOT / 'outputs/compute.lock'), timeout=180), subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as reader:
        try:
            for index, row in enumerate(rows, 1):
                source = ROOT / row['path']
                assert digest(source) == row['sha']
                folder = OUT / 'audio' / row['uid']
                folder.mkdir(parents=True, exist_ok=True)
                base_wav, base_rec = folder / 'vq48.wav', folder / 'vq48.json'
                combo_wav, combo_rec = folder / 'text_pitch_pause.wav', folder / 'text_pitch_pause.json'
                if not valid(base_rec, base_wav, row['sha']):
                    x, _ = preprocess(source, config)
                    y, _, _ = anon.convert(x, 'vq48')
                    save_audio(base_wav, y, config)
                    write_json(base_rec, {'input_sha': row['sha'], 'wav_sha': digest(base_wav),
                                          'embedding': asv.embed(base_wav).tolist()})
                if not valid(combo_rec, combo_wav, row['sha']):
                    reading_path = folder / 'piper.wav'
                    if not reading_path.exists():
                        reader.stdin.write(json.dumps({'source': str(source),
                                                       'output': str(reading_path)}) + '\n')
                        reader.stdin.flush()
                        reply = json.loads(reader.stdout.readline())
                        if 'error' in reply:
                            raise RuntimeError(f"{row['uid']}: {reply['error']}")
                        write_json(folder / 'piper.json', {'input_sha': row['sha'],
                            'wav_sha': digest(reading_path), 'decoded': reply['transcript']})
                    source_reading = json.loads((folder / 'piper.json').read_text())
                    assert source_reading['input_sha'] == row['sha']
                    assert source_reading['wav_sha'] == digest(reading_path)
                    reading = standard_reading(reading_path, config)
                    y, trace, _ = anon.convert(reading, 'vq48', PitchTemplate())
                    pitched_path = folder / 'pitched.wav'
                    save_audio(pitched_path, y, {**config, 'min_seconds': 0.1})
                    z = compress(np.asarray(y, dtype=np.float32))
                    assert np.isfinite(z).all() and len(z) >= 1600
                    peak = np.max(np.abs(z))
                    if peak > .99:
                        z *= .99 / peak
                    save_audio(combo_wav, z, {**config, 'min_seconds': 0.1})
                    write_json(combo_rec, {'input_sha': row['sha'], 'wav_sha': digest(combo_wav),
                        'reading_sha': digest(reading_path), 'pitched_sha': digest(pitched_path),
                        'decoded': source_reading['decoded'],
                        'embedding': asv.embed(combo_wav).tolist(),
                        'pitch_trace': trace.get('f0_perturbation')})
                if index % 8 == 0:
                    print('INFER', index, '/', len(rows), flush=True)
        finally:
            reader.stdin.close()


if __name__ == '__main__':
    run()
