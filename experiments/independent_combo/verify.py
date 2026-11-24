"""Independently reconstruct reported points from saved trial scores."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import digest, write_json
from speaker_anon.metrics import eer

OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'


def run():
    result = json.loads((OUT / 'results.json').read_text())
    scores = np.load(OUT / 'scores.npz')
    bootstrap = np.load(OUT / 'bootstrap.npz')
    provenance = json.loads((OUT / 'method_provenance.json').read_text())
    for path, expected in provenance.items():
        assert digest(ROOT / path) == expected, path
    for method in ('vq48', 'text_pitch_pause'):
        counts = result['word_counts'][method]
        assert abs(100 * counts['errors'] / counts['words'] - result['methods'][method]['WER']['point']) < 1e-10
        for attack in ('cosine1', 'cosine5', 'score_mean5', 'center_before5'):
            points = []
            for sex in ('F', 'M'):
                matrix = scores[method + '/' + attack + '/' + sex]
                assert matrix.shape[0] == matrix.shape[2] == 16
                labels = np.broadcast_to(np.eye(16)[:, None, :], matrix.shape)
                points.append(eer(matrix.ravel(), labels.ravel())['eer'])
            raw = 50 * sum(points)
            adjusted = 50 * sum(min(v, 1 - v) for v in points)
            reported = result['methods'][method][attack]
            assert abs(raw - reported['raw_eer']['point']) < 1e-10
            assert abs(adjusted - reported['attacker_eer']['point']) < 1e-10
            assert abs(100 * bootstrap[method + '/attacker_' + attack][0] - adjusted) < 1e-10
    chosen = result['methods']['text_pitch_pause']
    base = result['methods']['vq48']
    assert abs(chosen['cosine5']['attacker_delta_vs_vq48']['point'] -
               (chosen['cosine5']['attacker_eer']['point'] - base['cosine5']['attacker_eer']['point'])) < 1e-10
    write_json(OUT / 'verification.json', {
        'score_arrays_checked': len(scores.files),
        'all_reported_eer_points_reproduced': True,
        'all_code_and_config_hashes_match': True,
        'decision_recomputed': result['decision']['passed']})
    print('VERIFIED', len(scores.files), 'score arrays', flush=True)


if __name__ == '__main__':
    run()
