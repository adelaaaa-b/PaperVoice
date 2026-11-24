"""Bounded, atomic downloads. No ETag-as-checksum or implicit mirror fallbacks."""
import datetime
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time
import urllib.request

COMMIT = "22c298edfa3ef92accf347053cd00826702a2c0d"
SB_REV = "356e347b73885161e8996d9a79b6588dc8bf9f9b"
BASE_REV = "54074b1c16f4de6a5ad59affb4caa8f2ea03a119"
RELEASE = "https://github.com/deep-privacy/SA-toolkit/releases/download/"
FILES = [
 ("no_vq", "hifigan_bn_tdnnf_wav2vec2_100h_aug_v1/final.pt", "models/no_vq/final.pt", 1369046097),
 ("vq48", "hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt", "models/vq48/final.pt", 1369146117),
 ("no_vq_conf", "bn_tdnnf_wav2vec2_100h_aug_v1/conf.pt", "third_party/SA-toolkit/egs/asr/librispeech/exp/chain/bn_tdnnf_wav2vec2_100h_aug/conf.pt", 617),
 ("vq48_conf", "bn_tdnnf_wav2vec2_vq_48_v1/conf.pt", "third_party/SA-toolkit/egs/asr/librispeech/exp/chain/bn_tdnnf_wav2vec2_vq_48/conf.pt", 681),
 ("asv", "resnet_v1/final.jit", "models/asv/resnet_v1/final.jit", 33589148),
]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def validate_archive(path):
    # Reading through the gzip footer validates CRC and rejects truncated streams.
    with gzip.open(path,"rb") as f:
        while f.read(8*1024*1024):
            pass

def download_one(root, name, url, rel, expected=None, revision=None):
    path=Path(root)/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(str(path)+".download.lock","w") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        return _download_one(root,name,url,rel,expected,revision)

def _download_one(root, name, url, rel, expected=None, revision=None):
    root = Path(root)
    lockpath = root / "configs/resources.lock.json"
    lock = json.loads(lockpath.read_text()) if lockpath.exists() else {"schema_version": 1, "resources": {}}
    path = root / rel
    old = lock["resources"].get(name, {})
    if path.exists() and (expected is None or path.stat().st_size == expected):
        checksum = sha256(path)
        if old.get("sha256") == checksum and old.get("url") == url:
            try:
                if rel.endswith(".tar.gz"):
                    validate_archive(path)
                print(f"REUSE {name}", flush=True)
                return old
            except (EOFError,OSError) as e:
                print(f"INVALID existing archive {name}: {e}",flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if rel.endswith(".tar.gz") and path.exists() and expected and path.stat().st_size<expected:
        os.replace(path,tmp)
    for attempt in range(3):
        try:
            print(f"DOWNLOAD {name} attempt={attempt+1}", flush=True)
            if rel.endswith(".tar.gz") and expected:
                # Bounded ranges survive servers/proxies closing long transfers.
                offset=tmp.stat().st_size if tmp.exists() else 0
                if offset>=expected:
                    tmp.unlink(); offset=0
                def fetch_range(bounds):
                    begin,end=bounds
                    deadline=time.monotonic()+60
                    req=urllib.request.Request(url,headers={"Range":f"bytes={begin}-{end}","User-Agent":"N015-resource-audit/1.0"})
                    with urllib.request.urlopen(req,timeout=15) as r:
                        if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {begin}-{end}/{expected}":
                            raise ValueError("server_did_not_honor_exact_range")
                        chunks=[]
                        while chunk:=r.read(65536):
                            chunks.append(chunk)
                            if time.monotonic()>deadline:raise TimeoutError("range_wall_time_exceeded_60s")
                        block=b"".join(chunks)
                    if len(block)!=end-begin+1:
                        raise ValueError("truncated_range")
                    return block
                while offset<expected:
                    ranges=[(b,min(b+4*1024*1024,expected)-1) for b in range(offset,min(offset+16*1024*1024,expected),4*1024*1024)]
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        for bounds,block in zip(ranges,pool.map(fetch_range,ranges)):
                            with open(tmp,"ab") as f:f.write(block)
                            offset=bounds[1]+1
                            print(f"PROGRESS {name} {offset}/{expected}",flush=True)
                content_length=expected
            else:
                req = urllib.request.Request(url, headers={"User-Agent": "N015-resource-audit/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                    content_length=int(r.headers["Content-Length"]) if r.headers.get("Content-Length") else None
                    while b := r.read(4 * 1024 * 1024):
                        f.write(b)
            size = tmp.stat().st_size
            if content_length is not None and size!=content_length:
                raise ValueError(f"HTTP body truncated: {size} != Content-Length {content_length}")
            if expected is not None and size != expected:
                raise ValueError(f"size mismatch: {size} != {expected}")
            if rel.endswith(".tar.gz"):
                validate_archive(tmp)
            checksum = sha256(tmp)
            os.replace(tmp, path)
            record = {"url": url, "path": rel, "revision": revision, "bytes": size,
                      "sha256": checksum, "downloaded_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
            with open(lockpath.with_suffix(".guard"), "w") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                lock = json.loads(lockpath.read_text()) if lockpath.exists() else {"schema_version":1,"resources":{}}
                lock["resources"][name] = record
                staging = lockpath.with_suffix(".tmp")
                staging.write_text(json.dumps(lock, indent=2))
                staging.replace(lockpath)
            print(f"VERIFIED {name} bytes={size} sha256={checksum}", flush=True)
            return record
        except Exception as e:
            print(f"ERROR {name}: {type(e).__name__}: {e}", flush=True)
            if attempt == 2:
                raise
            time.sleep(2 * (attempt+1))

def download(root, groups=("models", "asr", "data")):
    failures = []
    entries = []
    if "models" in groups:
        entries += [(n, RELEASE+u, p, s, u.split('/')[0]) for n,u,p,s in FILES]
    if "asr" in groups:
        for repo, rev, prefix, names in [
            ("speechbrain/asr-wav2vec2-librispeech", SB_REV, "models/asr/speechbrain", ["hyperparams.yaml", "asr.ckpt", "wav2vec2.ckpt", "tokenizer.ckpt"]),
            ("facebook/wav2vec2-large-960h-lv60-self", BASE_REV, "models/asr/base", ["config.json", "preprocessor_config.json", "pytorch_model.bin", "tokenizer_config.json", "vocab.json", "special_tokens_map.json"]),
        ]:
            for filename in names:
                entries.append((f"{repo}/{filename}", f"https://huggingface.co/{repo}/resolve/{rev}/{filename}", f"{prefix}/{filename}", None, rev))
    if "data" in groups:
        for split in ("dev-clean", "test-clean"):
            entries.append((split, f"https://www.openslr.org/resources/12/{split}.tar.gz", f"data/archives/{split}.tar.gz", {"dev-clean":337926286,"test-clean":346663984}[split], "LibriSpeech-12"))
    for args in entries:
        try:
            download_one(root, *args)
        except Exception as e:
            failures.append({"resource": args[0], "error": str(e)})
    Path(root, "reports/download_failures.json").write_text(json.dumps(failures, indent=2))
    return failures

def extract_data(root):
    root = Path(root)
    for split in ("dev-clean", "test-clean"):
        archive = root / f"data/archives/{split}.tar.gz"
        dest = root / "data"
        if not archive.exists():
            continue
        marker = dest / "LibriSpeech" / split / ".extracted"
        if marker.exists():
            continue
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                p = (dest / m.name).resolve()
                if not p.is_relative_to(dest.resolve()) or m.issym() or m.islnk():
                    raise ValueError("unsafe data archive")
            t.extractall(dest)
        marker.touch()

