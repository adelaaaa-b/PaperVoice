"""Single-file PaperVoice text resynthesis mode. Run with the core interpreter."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from speaker_anon.config import ROOT, load_config
from speaker_anon.audio import preprocess, save_audio
from speaker_anon.anonymizer import Anonymizer

READER = Path(__file__).with_name('synth.py')


def standard_reading(path, config):
    # Preserve very short answers. Pad with silence only for the existing model's minimum.
    samples, _ = preprocess(path, {**config, 'min_seconds': 0.001})
    missing = int(config['min_seconds'] * config['sample_rate']) - samples.shape[-1]
    return np.pad(samples, ((0, 0), (0, max(missing, 0))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        sys.exit('Choose a new output path')
    config = load_config()
    source, _ = preprocess(args.input, config)
    with tempfile.TemporaryDirectory() as tmp:
        source_path = Path(tmp)/'source.wav'
        reading = Path(tmp)/'reading.wav'
        save_audio(source_path, source[0], config)
        subprocess.run([str(ROOT/'.venv-resynthesis/bin/python'), str(READER),
                        str(source_path), str(reading)], check=True)
        audio, _, _ = Anonymizer(config).convert(standard_reading(reading, config), 'vq48')
        save_audio(args.output, audio, config)
