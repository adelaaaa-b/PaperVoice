from collections import Counter
from speaker_anon.benchmark import build_trials

def test_fixed_trial_counts_and_source_labels():
    rows=[]
    for sex in ("M","F"):
        for s in range(10):
            for u in range(10):
                rows.append({"speaker_id":f"{sex}{s}","sex":sex,"utterance_id":f"{sex}{s}_{u}","role":"enroll" if u<3 else "test"})
    trials=build_trials(rows)
    assert len(trials)==7000
    for protocol in set(t["protocol"] for t in trials):
        assert Counter(t["label"] for t in trials if t["protocol"]==protocol)=={1:140,0:1260}
    assert all(t["label"]==int(t["enroll_speaker_id"]==t["test_speaker_id"]) for t in trials)
