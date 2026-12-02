"""Download the pinned upstream source without changing experiment resource locks."""
import hashlib
import shutil
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '22c298edfa3ef92accf347053cd00826702a2c0d'
SHA256 = '3325d9b3a42a38f6be787fddf306c068e7f07fa38ab3f5d871c69b8e5082a5b8'


def normalize_vendor(destination):
    wrapper = destination / 'satools'
    if (wrapper / 'satools').is_dir():
        staging = destination / '_package'
        wrapper.rename(staging)
        (staging / 'satools').rename(wrapper)
        shutil.rmtree(staging)
    definitions = destination / 'architectures'
    definitions.mkdir(exist_ok=True)
    for relative in ['egs/vc/libritts/local/tuning/hifigan.py',
                     'egs/asr/librispeech/local/chain/tuning/tdnnf_wav2vec2.py',
                     'egs/asr/librispeech/local/chain/tuning/tdnnf_wav2vec2_vq.py']:
        src = destination / relative
        if src.exists():shutil.copy2(src, definitions / src.name)
        elif not (definitions / src.name).exists():raise FileNotFoundError(relative)
    for relative in ('satools/infer_helper.py', 'satools/hifigan/model.py'):
        path = destination / relative
        text = path.read_text().replace('os.path.dirname(os.path.dirname(satools.__path__[0]))', 'os.path.dirname(satools.__path__[0])')
        text = text.replace('/../../egs/PLACE/PLACE/', '/../egs/PLACE/PLACE/')
        text = text.replace('config_path = install_path + "/" + model_state["task_path"] + "/" + model_state["base_model_path"]', 'config_path = os.path.join(install_path, "architectures", os.path.basename(model_state["base_model_path"]))')
        if relative.endswith('infer_helper.py'):
            start=text.index('    if not os.path.exists(config_path):')
            end=text.index('    spec = ',start)
            text=text[:start]+'    if not os.path.exists(config_path):\n        raise FileNotFoundError("Missing bundled architecture: " + config_path)\n'+text[end:]
        notice = '# PaperVoice adaptation: resolve bundled architectures and package paths.\n'
        if not text.startswith(notice):
            text = notice + text
        path.write_text(text)
    for p in list(destination.iterdir()):
        if p.name in ('satools','architectures','LICENSE'):continue
        if p.is_dir():shutil.rmtree(p)
        else:p.unlink()
    (destination/'pyproject.toml').write_text('''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "satools"
version = "1.0"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["."]
include = ["satools*"]
''')
    for path in destination.rglob('*.md'):
        if 'license' not in path.name.lower():path.unlink()


def main():
    destination = ROOT/'vendor'
    if destination.exists():
        raise SystemExit('Upstream directory exists; refusing to overwrite it.')
    archive = ROOT/'vendor-source.tar.gz'
    archive.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://codeload.github.com/deep-privacy/SA-toolkit/tar.gz/{COMMIT}'
    if not archive.exists():
        temporary = archive.with_suffix('.part')
        try:
            with urllib.request.urlopen(url, timeout=120) as source, temporary.open('wb') as target:
                for chunk in iter(lambda: source.read(1024*1024), b''):
                    target.write(chunk)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
                raise ValueError('Upstream archive checksum mismatch')
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Existing upstream archive checksum mismatch')
    with tarfile.open(archive) as bundle:
        members = []
        for member in bundle.getmembers():
            stripped = '/'.join(Path(member.name).parts[1:])
            if not stripped:
                continue
            member.name = stripped
            target = (destination/stripped).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError('Archive path escape')
            if member.islnk() or member.isdev() or member.isfifo():
                raise ValueError('Unsupported archive entry')
            if member.issym() and not (target.parent/member.linkname).resolve().is_relative_to(destination.resolve()):
                raise ValueError('Archive symlink escape')
            members.append(member)
        destination.mkdir()
        for member in members:
            bundle.extract(member, destination)
    normalize_vendor(destination)
    archive.unlink()
    print('Pinned upstream source extracted and verified')


if __name__ == '__main__':
    main()
