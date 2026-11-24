import csv
from pathlib import Path
import random
import soundfile as sf
from .config import digest, write_json
from .resources import extract_data

FIELDS=["utterance_id","speaker_id","sex","chapter","split","role","path","seconds","reference_text","input_sha256","chapter_rule"]

def write_csv(path,rows,fields):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def read_manifest(path):
    with open(path,newline="") as f:
        return list(csv.DictReader(f))

def prepare(c,split="test-clean",speakers_per_sex=10):
    extract_data(c["root"])
    data=Path(c["data_dir"])/"LibriSpeech"
    metadata=data/"SPEAKERS.TXT"
    if not metadata.exists() or not (data/split).exists():
        raise FileNotFoundError(f"dataset_missing:{split}")
    sexes={}
    for line in metadata.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith(";"):
            parts=[p.strip() for p in line.split("|")]
            if len(parts)>=3 and parts[2]==split:
                sexes[parts[0]]=parts[1]
    candidates={}
    for transcript in sorted((data/split).glob("*/*/*.trans.txt")):
        for line in transcript.read_text().splitlines():
            uid,text=line.split(" ",1)
            wav=transcript.parent/f"{uid}.flac"
            info=sf.info(wav)
            sid,chapter,_=uid.split("-")
            if c["min_seconds"]<=info.duration<=c["max_seconds"]:
                candidates.setdefault(sid,[]).append({"utterance_id":uid,"speaker_id":sid,"sex":sexes[sid],"chapter":chapter,
                    "split":split,"path":str(wav.relative_to(Path(c["root"]))),"seconds":info.duration,"reference_text":text})
    rng=random.Random(c["seed"])
    chosen=[]
    for sex in ("M","F"):
        eligible=sorted(s for s,items in candidates.items() if sexes[s]==sex and len(items)>=10)
        if len(eligible)<speakers_per_sex:
            raise ValueError(f"insufficient_eligible_speakers:{sex}")
        chosen.extend(rng.sample(eligible,speakers_per_sex))
    rows=[]
    for sid in chosen:
        items=sorted(candidates[sid],key=lambda x:x["utterance_id"])
        chapters=sorted(set(x["chapter"] for x in items))
        valid=[ch for ch in chapters if sum(x["chapter"]==ch for x in items)>=7 and sum(x["chapter"]!=ch for x in items)>=3]
        if valid:
            ch=rng.choice(valid)
            test=rng.sample([x for x in items if x["chapter"]==ch],7)
            enrollment=rng.sample([x for x in items if x["chapter"]!=ch],3)
            rule="enroll_and_test_chapters_disjoint"
        else:
            picked=rng.sample(items,10)
            enrollment,test=picked[:3],picked[3:]
            rule="relaxed_chapter_overlap_utterances_disjoint"
        for role,values in (("enroll",enrollment),("test",test)):
            for row in values:
                row.update(role=role,chapter_rule=rule,input_sha256=digest(Path(c["root"])/row["path"]))
                rows.append(row)
    rows=sorted(rows,key=lambda x:(x["speaker_id"],x["role"],x["utterance_id"]))
    name="test_mini" if split=="test-clean" and speakers_per_sex==10 else f"{split}_debug_{speakers_per_sex*2}spk"
    path=Path(c["data_dir"])/"manifests"/(name+".csv")
    write_csv(path,rows,FIELDS)
    write_json(path.with_suffix(".json"),{"seed":c["seed"],"split":split,"speakers":len(chosen),"utterances":len(rows),
        "enrollment":3*len(chosen),"test":7*len(chosen),"manifest_sha256":digest(path),"selection":"sorted_candidates_then_seeded_sampling"})
    if split=="dev-clean":
        smoke=Path(c["data_dir"])/"smoke"
        smoke.mkdir(parents=True,exist_ok=True)
        row=next(r for r in rows if r["role"]=="test")
        x,sr=sf.read(Path(c["root"])/row["path"],dtype="float32")
        sf.write(smoke/"input.wav",x,sr,subtype="FLOAT")
        (smoke/"reference.txt").write_text(row["reference_text"]+"\n")
        write_json(smoke/"source.json",row)
    return path

def validate_manifest(rows,c):
    if len({r["utterance_id"] for r in rows})!=len(rows):
        raise ValueError("duplicate_utterance")
    for sid in set(r["speaker_id"] for r in rows):
        group=[r for r in rows if r["speaker_id"]==sid]
        if sum(r["role"]=="enroll" for r in group)!=3 or sum(r["role"]=="test" for r in group)!=7:
            raise ValueError("manifest_requires_3_enroll_7_test")
        if len(set(r["sex"] for r in group))!=1 or len(set(r["split"] for r in group))!=1:
            raise ValueError("inconsistent_source_metadata")
    for r in rows:
        p=Path(c["root"])/r["path"]
        if digest(p)!=r["input_sha256"]:
            raise ValueError(f"manifest_input_changed:{r['utterance_id']}")
