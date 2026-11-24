"""Download the pinned upstream source without changing experiment resource locks."""
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '22c298edfa3ef92accf347053cd00826702a2c0d'
SHA256 = '3325d9b3a42a38f6be787fddf306c068e7f07fa38ab3f5d871c69b8e5082a5b8'


def main():
    destination = ROOT/'third_party/SA-toolkit'
    if destination.exists():
        raise SystemExit('Upstream directory exists; refusing to overwrite it.')
    archive = ROOT/'third_party/sa-source.tar.gz'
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
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/source-provenance.json').write_text(json.dumps({
        'source_url': url, 'commit': COMMIT, 'archive_sha256': SHA256,
        'archive_bytes': archive.stat().st_size, 'full_repository': True}, indent=2)+'\n')
    print('Pinned upstream source extracted and verified')


if __name__ == '__main__':
    main()
