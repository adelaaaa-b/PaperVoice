"""Structural checks: counts alone never establish experiment completeness."""
from collections import Counter

TRIAL_FIELDS=("protocol","enroll_condition","test_condition","sex","enroll_speaker_id",
              "test_utterance_id","test_speaker_id","label")

def trial_key(row):
    return tuple(str(row[k]) for k in TRIAL_FIELDS)

def validate_coverage(manifest,asr,scores,trials,conditions,protocols):
    ids=[r["utterance_id"] for r in manifest]
    if len(ids)!=len(set(ids)):
        raise ValueError("duplicate_manifest_utterance")
    speakers={r["speaker_id"]:r["sex"] for r in manifest}
    for sid,sex in speakers.items():
        rows=[r for r in manifest if r["speaker_id"]==sid]
        if Counter(r["role"] for r in rows)!={"enroll":3,"test":7} or any(r["sex"]!=sex for r in rows):
            raise ValueError("invalid_speaker_split")
    expected_asr={(c,r["utterance_id"]) for c in conditions for r in manifest if r["role"]=="test"}
    keys=[(r["condition"],r["utterance_id"]) for r in asr]
    if len(keys)!=len(set(keys)) or set(keys)!=expected_asr:
        raise ValueError("asr_coverage_mismatch")
    expected=set()
    for protocol,reg,probe in protocols:
        for r in manifest:
            if r["role"]!="test":continue
            for sid,sex in speakers.items():
                if sex==r["sex"]:
                    expected.add(tuple(map(str,(protocol,reg,probe,sex,sid,r["utterance_id"],r["speaker_id"],int(sid==r["speaker_id"])))))
    for name,rows in (("trials",trials),("scores",scores)):
        keys=[trial_key(r) for r in rows]
        if len(keys)!=len(set(keys)) or set(keys)!=expected:
            raise ValueError(f"{name}_coverage_mismatch")
    return True
