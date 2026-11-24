"""Verify/download locked weights without editing the frozen resource manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=['product', 'evaluation', 'data'], default='product')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    resources = json.loads((ROOT/'configs/resources.lock.json').read_text())['resources']
    for key, item in resources.items():
        if args.scope == 'product' and key not in ('vq48', 'vq48_conf'):
            continue
        if args.scope == 'evaluation' and item['path'].startswith('data/'):
            continue
        if args.scope == 'data' and not item['path'].startswith('data/'):
            continue
        path = ROOT/item['path']
        if path.is_file():
            if path.stat().st_size != item['bytes'] or checksum(path) != item['sha256']:
                raise ValueError('Changed resource; refusing to overwrite: '+item['path'])
            print(key+': verified', flush=True)
            continue
        if args.verify_only:
            raise FileNotFoundError(item['path'])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix+'.part')
        try:
            with urllib.request.urlopen(item['url'], timeout=120) as source, temporary.open('wb') as target:
                for block in iter(lambda: source.read(8*1024*1024), b''):
                    target.write(block)
            if temporary.stat().st_size != item['bytes'] or checksum(temporary) != item['sha256']:
                raise ValueError('Downloaded resource checksum mismatch: '+key)
            temporary.replace(path)
            print(key+': downloaded and verified', flush=True)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
