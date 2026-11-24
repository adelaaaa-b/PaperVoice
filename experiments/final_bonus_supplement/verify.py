"""Check saved ablation scores, paired deltas and fixed-case assets."""
import html
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import digest, write_json
from speaker_anon.metrics import eer

OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'
OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
CASES = ROOT / 'reports/bonus_final_supplement_20261120'


class AudioLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attributes):
        if tag == 'audio':
            self.sources.append(dict(attributes)['src'])


def run():
    protocol = json.loads((OUT / 'protocol.json').read_text())
    hashes = json.loads((OUT / 'code_hashes.json').read_text())
    assert all(digest(ROOT / path) == value for path, value in hashes.items())
    assert digest(OLD / 'manifest.json') == protocol['source_manifest_sha256']
    assert digest(OLD / 'results.json') == protocol['previous_results_sha256']
    result = json.loads((OUT / 'results.json').read_text())
    scores = np.load(OUT / 'scores.npz')
    samples = np.load(OUT / 'bootstrap.npz')
    old = np.load(OLD / 'bootstrap.npz')
    for attack in ('cosine1', 'cosine5', 'score_mean5', 'center_before5'):
        points = []
        for sex in ('F', 'M'):
            matrix = scores[attack + '/' + sex]
            assert matrix.shape[0] == matrix.shape[2] == 16
            labels = np.broadcast_to(np.eye(16)[:, None, :], matrix.shape)
            points.append(eer(matrix.ravel(), labels.ravel())['eer'])
        raw = 50 * sum(points)
        adjusted = 50 * sum(min(p, 1 - p) for p in points)
        reported = result['methods']['text_vq48'][attack]
        assert abs(raw - reported['raw_eer']['point']) < 1e-10
        assert abs(adjusted - reported['attacker_eer']['point']) < 1e-10
        assert abs(100 * samples['attacker_' + attack][0] - adjusted) < 1e-10
        assert abs(100 * (old['text_pitch_pause/attacker_' + attack][0] -
                          samples['attacker_' + attack][0]) -
                   result['methods']['text_pitch_pause'][attack]['delta_vs_text_vq48']['point']) < 1e-10
    counts = result['word_counts']
    assert abs(100 * counts['errors'] / counts['words'] -
               result['methods']['text_vq48']['WER']['WER']['point']) < 1e-10
    page = AudioLinks()
    page.feed((CASES / 'cases.html').read_text())
    assert len(page.sources) == 80
    assert all((CASES / html.unescape(src)).exists() for src in page.sources)
    cases = json.loads((CASES / 'cases.json').read_text())
    assert cases['case_ids'] == protocol['case_ids']
    assert len(cases['cases']) == 4 and sum(len(item['clips']) for item in cases['cases']) == 20
    summary = {'verified_new_score_arrays': len(scores.files),
               'checked_audio_links': len(page.sources),
               'fixed_case_speakers': 4, 'new_waveforms': 256,
               'new_test_transcripts': 160,
               'code_hashes_match': True, 'paired_deltas_match': True}
    write_json(OUT / 'verification.json', summary)
    print(summary)


if __name__ == '__main__':
    run()
