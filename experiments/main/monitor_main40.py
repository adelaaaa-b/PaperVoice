"""Compact read-only progress snapshot, without importing model libraries."""
import json
import os
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/benchmarks/main40_20261029'
def read(p):return json.loads(p.read_text()) if p.exists() else None
result={'main':read(OUT/'progress.json'),'baseline':read(OUT/'new20_baseline/progress.json'),'f0':read(OUT/'new20_f0/progress.json'),'analysis':read(OUT/'analysis_progress.json'),'failure':read(OUT/'failure.json')}
p=read(OUT/'process.json')
if p:
    try:os.kill(p['pid'],0);alive=True
    except ProcessLookupError:alive=False
    result['process_alive']=alive;result['pid']=p['pid']
print(json.dumps(result,ensure_ascii=False))
