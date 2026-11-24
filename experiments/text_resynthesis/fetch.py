"""Fetch the pinned generator files. No project or user audio is uploaded."""
from pathlib import Path
import subprocess
import hashlib
import json
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'models/text_resynthesis'
SOURCES = [
    ('whisper', 'Systran/faster-whisper-small.en', 'd1d751a5f8271d482d14ca55d9e2deeebbae577f', '',
     ['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt']),
    ('piper', 'rhasspy/piper-voices', 'e9ab671f2a0e50a701b34361136ba3e6a3a9eb0c', 'en/en_US/lessac/medium/',
     ['en_US-lessac-medium.onnx', 'en_US-lessac-medium.onnx.json', 'MODEL_CARD'])
]
def checksum(path):
    with path.open('rb') as source:
        result = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


if __name__ == '__main__':
    expected = json.loads(Path(__file__).with_name('reader-sha256.json').read_text())
    for folder, repo, revision, prefix, files in SOURCES:
        target = MODELS / folder
        target.mkdir(parents=True, exist_ok=True)
        for name in files:
            path = target / name
            required = expected[f'{folder}/{name}']
            if path.exists() and checksum(path) == required:
                continue
            url = f'https://huggingface.co/{repo}/resolve/{revision}/{prefix}{name}'
            with tempfile.NamedTemporaryFile(dir=target, delete=False) as staging:
                tmp = Path(staging.name)
            try:
                subprocess.run(['curl','-fLsS','--retry','3',url,'-o',str(tmp)],check=True)
                if checksum(tmp) != required:
                    raise ValueError(f'Checksum mismatch for {folder}/{name}')
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
