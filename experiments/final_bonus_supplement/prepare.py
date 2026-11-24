"""Freeze the text-only ablation against the completed independent experiment."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from speaker_anon.config import digest, write_json

OLD = ROOT / 'outputs/benchmarks/independent_combo_20261120'
OUT = ROOT / 'outputs/benchmarks/final_bonus_supplement_20261120'
HASHED = (
    'experiments/final_bonus_supplement/prepare.py',
    'experiments/final_bonus_supplement/bench.py',
    'experiments/final_bonus_supplement/asr.py',
    'experiments/final_bonus_supplement/score.py',
    'experiments/text_resynthesis/convert.py',
    'configs/phase1.yaml',
    'configs/resources.lock.json',
)


def save_frozen(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'frozen_record_changed:{path.name}')
    else:
        write_json(path, value)


def run():
    for name in ('manifest.json', 'protocol.json', 'results.json',
                 'scores.npz', 'bootstrap.npz', 'verification.json'):
        if not (OLD / name).is_file():
            raise FileNotFoundError(OLD / name)
    rows = json.loads((OLD / 'manifest.json').read_text())
    if len(rows) != 256 or len({row['uid'] for row in rows}) != 256:
        raise ValueError('independent_manifest_incomplete')
    verification = json.loads((OLD / 'verification.json').read_text())
    if not verification.get('all_reported_eer_points_reproduced'):
        raise ValueError('independent_scores_not_verified')
    case_ids = {}
    for sex in ('F', 'M'):
        speakers = {row['sid'] for row in rows if row['sex'] == sex}
        if len(speakers) != 16:
            raise ValueError('independent_cohort_incomplete')
        case_ids[sex] = sorted(speakers, key=lambda sid: hashlib.sha256(
            ('n015-final-case-20261120:' + sid).encode()).hexdigest())[:2]
    protocol = {
        'status': 'final supplemental round, exploratory ablation frozen before new model scoring',
        'source_manifest_sha256': digest(OLD / 'manifest.json'),
        'source_protocol_sha256': digest(OLD / 'protocol.json'),
        'previous_results_sha256': digest(OLD / 'results.json'),
        'methods': ['vq48', 'text_vq48', 'text_pitch_pause'],
        'new_method': 'text_vq48 = cached transcript and reading -> VQ48 without pitch template or pause compression',
        'comparison': 'same 32 speakers, 3 enrollment and 5 test composites, target 6081, evaluator and paired bootstrap',
        'attacks': ['cosine1', 'cosine5', 'score_mean5', 'center_before5'],
        'utility': 'word-weighted WER',
        'decision': 'diagnostic attribution; compare text-only with baseline and frozen combo',
        'case_selection': 'two F and two M IDs with the smallest sha256 of n015-final-case-20261120:SID',
        'case_ids': case_ids,
        'short_output_asr': 'pad only ASR copy to 3 seconds in FLOAT WAV if needed',
        'bootstrap_seed': 20112027,
        'bootstrap_repeats': 2000,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save_frozen(OUT / 'protocol.json', protocol)
    save_frozen(OUT / 'code_hashes.json', {name: digest(ROOT / name) for name in HASHED})
    print('FROZEN', len(rows), 'files', sum(map(len, case_ids.values())), 'cases')


if __name__ == '__main__':
    run()
