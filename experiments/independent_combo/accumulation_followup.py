"""Post-hoc AA1-to-AA5 diagnostic from already frozen bootstrap arrays."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import write_json

OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'


def summary(values):
    return {'point_pp': float(values[0]),
            'paired_ci95_pp': np.percentile(values[1:], [2.5, 97.5]).tolist()}


def run():
    samples = np.load(OUT / 'bootstrap.npz')
    base = 100 * (samples['vq48/attacker_cosine1'] - samples['vq48/attacker_cosine5'])
    combo = 100 * (samples['text_pitch_pause/attacker_cosine1'] -
                   samples['text_pitch_pause/attacker_cosine5'])
    result = {'status': 'post-hoc secondary analysis; no new inference or speakers',
              'source': 'bootstrap.npz; same paired sex-stratified 2000 draws',
              'metric': 'attacker-oriented AA1 EER minus AA5 EER',
              'vq48': summary(base), 'text_pitch_pause': summary(combo),
              'baseline_minus_combo_decline': summary(base - combo)}
    write_json(OUT / 'accumulation_followup.json', result)
    print(result)


if __name__ == '__main__':
    run()
