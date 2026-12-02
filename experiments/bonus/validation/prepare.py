"""Freeze an unseen VCTK cohort using metadata and duration only."""
import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

import requests
import soundfile as sf

from core.config import ROOT, digest, write_json

API = 'https://datasets-server.huggingface.co/rows'
DATASET = 'kth-tmh/vctk'
OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'
DATA = ROOT / 'data/VCTK'
SOURCES = DATA / 'original'
OFFSETS = tuple(range(0, 36716, 700))


def request_rows(offset, length):
    for attempt in range(7):
        try:
            response = requests.get(API, params=dict(dataset=DATASET, config='default',
                split='train', offset=offset, length=length), timeout=45)
            response.raise_for_status()
            payload = response.json()
            if len(payload['rows']) != length:
                raise ValueError(f'Expected {length} rows at offset {offset}')
            return payload['rows']
        except Exception:
            if attempt == 6:
                raise
            time.sleep(min(5 * 2 ** attempt, 60))


def order(value):
    return hashlib.sha256(('n015-combo-20261120:' + str(value)).encode()).hexdigest()


def get_page(offset):
    return request_rows(offset, 100)


def source_candidates():
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pages = list(pool.map(get_page, OFFSETS))
    by_speaker = {}
    genders = {}
    for page in pages:
        for item in page:
            row = item['row']
            if '_mic1.flac' not in row['file'] or not row['text_id'].isdigit():
                continue
            sid = row['speaker_id']
            genders[sid] = row['gender']
            by_speaker.setdefault(sid, {})[row['text_id']] = dict(
                row_idx=item['row_idx'], uid=Path(row['file']).stem,
                sid=sid, sex=row['gender'], text_id=row['text_id'], reference=row['text'])
    chosen = []
    for sex in ('F', 'M'):
        eligible = [sid for sid, candidates in by_speaker.items()
                    if genders[sid] == sex and len(candidates) >= 16]
        assert len(eligible) >= 16, (sex, len(eligible))
        chosen.extend(sorted(eligible, key=order)[:16])
    rows = []
    for sid in chosen:
        rows.extend(sorted(by_speaker[sid].values(), key=lambda r: order(r['uid']))[:16])
    return rows


def fetch_one(job):
    row, fetched = job
    dest = SOURCES / f"{row['uid']}.flac"
    if not dest.exists():
        assert Path(fetched['file']).stem == row['uid']
        assert fetched['text'] == row['reference']
        url = fetched['audio'][0]['src']
        for attempt in range(5):
            try:
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                tmp = dest.with_suffix('.partial')
                tmp.write_bytes(response.content)
                sf.info(tmp)
                tmp.replace(dest)
                break
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    info = sf.info(dest)
    assert info.samplerate == 48000 and info.channels == 1
    return {**row, 'path': str(dest.relative_to(ROOT)), 'sha': digest(dest),
            'duration': info.duration}


def run(candidates_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCES.mkdir(parents=True, exist_ok=True)
    candidates_path = OUT / 'candidates.json'
    if candidates_path.exists():
        candidates = json.loads(candidates_path.read_text())
    else:
        frozen_candidates = ROOT / 'data/manifests/vctk_candidates.json'
        candidates = json.loads(frozen_candidates.read_text()) if frozen_candidates.exists() else source_candidates()
        assert len(candidates) == 512
        write_json(candidates_path, candidates)
    if candidates_only:
        print('CANDIDATES FROZEN', len(candidates), flush=True)
        return
    # Refresh signed audio URLs by page, not by recording. This keeps the
    # dataset server request count small and avoids its per-row rate limit.
    page_offsets = sorted({max(o for o in OFFSETS if o <= row['row_idx'])
                           for row in candidates if not (SOURCES / f"{row['uid']}.flac").exists()})
    page_rows = {}
    for offset in page_offsets:
        page_rows.update({x['row_idx']: x['row'] for x in request_rows(offset, 100)})
        time.sleep(.3)
    jobs = [(row, page_rows.get(row['row_idx'])) for row in candidates]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        downloaded = list(pool.map(fetch_one, jobs))
    by_speaker = {}
    for row in downloaded:
        by_speaker.setdefault(row['sid'], []).append(row)
    manifest = []
    for sid in sorted({row['sid'] for row in candidates}):
        selected = sorted(by_speaker.get(sid, []), key=lambda r: order(r['uid']))
        assert len(selected) == 16, (sid, len(selected))
        for i in range(8):
            components = selected[2 * i:2 * i + 2]
            source = []
            for component in components:
                audio, rate = sf.read(ROOT / component['path'], dtype='float32')
                assert rate == 48000 and audio.ndim == 1
                source.append(audio)
            uid = f'{sid}_pair{i + 1:02d}'
            path = DATA / 'composite' / (uid + '.flac')
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                import numpy as np
                sf.write(path, np.concatenate([source[0], np.zeros(9600, dtype='float32'), source[1]]),
                         48000, subtype='PCM_16')
            duration = sf.info(path).duration
            assert 3 <= duration <= 20, (uid, duration)
            manifest.append(dict(uid=uid, sid=sid, sex=components[0]['sex'],
                role='enroll' if i < 3 else 'test', path=str(path.relative_to(ROOT)),
                sha=digest(path), duration=duration,
                reference=' '.join(x['reference'].strip() for x in components),
                components=[{'uid': x['uid'], 'sha': x['sha'], 'text_id': x['text_id']}
                            for x in components]))
    assert len(manifest) == 256 and len({r['sha'] for r in manifest}) == 256
    assert sum(r['sex'] == 'F' for r in manifest) == 128
    protocol = dict(source='VCTK 0.92, kth-tmh/vctk HF audio cache',
        source_url='https://doi.org/10.7488/ds/2645',
        selection='Metadata-only speaker hash; 16F/16M, mic1. Each input joins two disjoint hash-ordered source clips with 200ms silence; 3 enroll + 5 test composites, each 3-20 seconds. Pairing frozen before inference.',
        rows=256, speakers=32, conditions=['vq48', 'text_pitch_pause'],
        chosen_method='text_pitch_pause frozen after 33-speaker development screen',
        inference='Source audio -> actual Whisper small.en -> Piper fixed reader -> author VQ48 with fixed PitchTemplate -> pause compression',
        target='6081', primary='attacker-oriented, sex-macro AA5 EER paired difference vs source VQ48',
        attacks=['cosine5', 'score_mean5', 'center_before5'],
        utility='word-weighted SpeechBrain WER',
        asr_evaluation='If a final output is shorter than 3 s, pad its ASR-only float32 WAV copy with trailing silence to exactly 3 s; original output WAV stays unchanged',
        decision='AA5 attacker EER +>=2 pp, paired 95% lower>0; WER delta paired 95% upper<=1 pp; no negative point delta on either secondary attack',
        bootstrap={'unit': 'speaker stratified by sex', 'repeats': 2000, 'seed': 20112027},
        candidate_manifest_sha=digest(candidates_path))
    for name, value in [('manifest', manifest), ('protocol', protocol)]:
        path = OUT / (name + '.json')
        if path.exists():
            assert json.loads(path.read_text()) == value
        else:
            write_json(path, value)
    tracked = sorted((ROOT / 'experiments/bonus').rglob('*.py'))
    tracked += sorted((ROOT / 'core').glob('*.py'))
    tracked += [ROOT / 'configs/phase1.yaml', ROOT / 'configs/resources.lock.json']
    provenance = {str(p.relative_to(ROOT)): digest(p) for p in tracked}
    frozen = OUT / 'method_provenance.json'
    if frozen.exists():
        assert json.loads(frozen.read_text()) == provenance, 'method_changed_after_freeze'
    else:
        write_json(frozen, provenance)
    print('FROZEN', len(manifest), 'files', len({r['sid'] for r in manifest}), 'speakers', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates-only', action='store_true')
    run(parser.parse_args().candidates_only)
