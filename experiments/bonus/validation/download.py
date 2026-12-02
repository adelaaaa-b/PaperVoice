"""Fetch only frozen VCTK source rows from the dataset's Parquet row groups."""
import bisect
import io
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/benchmarks/independent_combo_20261120'
SOURCES = ROOT / 'data/VCTK/original'


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=45)
        head.raise_for_status()
        self.url = head.url
        self.size = int(head.headers['Content-Length'])
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0 if whence == 0 else self.position if whence == 1 else self.size) + offset
        return self.position

    def read(self, count=-1):
        count = self.size - self.position if count < 0 else count
        if not count:
            return b''
        for attempt in range(6):
            try:
                response = self.session.get(self.url, headers={
                    'Range': f'bytes={self.position}-{self.position + count - 1}'}, timeout=120)
                response.raise_for_status()
                if len(response.content) != count:
                    raise OSError(f'Incomplete range: {len(response.content)}/{count}')
                self.position += count
                return response.content
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 20))


def run():
    SOURCES.mkdir(parents=True, exist_ok=True)
    candidates = json.loads((OUT / 'candidates.json').read_text())
    assert len(candidates) == 512
    response = requests.get('https://datasets-server.huggingface.co/parquet',
        params={'dataset': 'kth-tmh/vctk'}, timeout=45)
    response.raise_for_status()
    files = sorted(response.json()['parquet_files'], key=lambda x: x['filename'])
    assert len(files) == 10
    shards = []
    offset = 0
    for file in files:
        remote = RangeFile(file['url'])
        parquet = pq.ParquetFile(remote)
        shards.append((offset, remote, parquet, file['filename']))
        offset += parquet.metadata.num_rows
    assert offset == 36716
    starts = [shard[0] for shard in shards]
    pending = [c for c in candidates if not (SOURCES / (c['uid'] + '.flac')).exists()]
    for shard_no, (start, remote, parquet, filename) in enumerate(shards):
        selected = [c for c in pending if bisect.bisect_right(starts, c['row_idx']) - 1 == shard_no]
        if not selected:
            continue
        group_starts = [0]
        for group in range(parquet.metadata.num_row_groups):
            group_starts.append(group_starts[-1] + parquet.metadata.row_group(group).num_rows)
        by_group = {}
        for candidate in selected:
            local = candidate['row_idx'] - start
            group = bisect.bisect_right(group_starts, local) - 1
            by_group.setdefault(group, []).append((local - group_starts[group], candidate))
        for group, members in sorted(by_group.items()):
            table = parquet.read_row_group(group, columns=['speaker_id', 'audio', 'file', 'text', 'text_id', 'gender'])
            for local, candidate in members:
                row = table.slice(local, 1).to_pylist()[0]
                assert row['speaker_id'] == candidate['sid']
                assert Path(row['file']).stem == candidate['uid']
                assert row['text'] == candidate['reference']
                assert row['text_id'] == candidate['text_id']
                assert row['gender'] == candidate['sex']
                target = SOURCES / (candidate['uid'] + '.flac')
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix('.partial')
                tmp.write_bytes(row['audio']['bytes'])
                tmp.replace(target)
            print('FETCH', filename, 'group', group, 'files', len(members), flush=True)
        print('SHARD', filename, len(selected), 'files', flush=True)
    assert all((SOURCES / (c['uid'] + '.flac')).exists() for c in candidates)
    print('FETCH COMPLETE', len(candidates), flush=True)


if __name__ == '__main__':
    run()
