"""Separate generator environment. Input contains only source and destination paths."""
import json
import sys
from pathlib import Path
from synth import TextReader

reader = TextReader()
for line in sys.stdin:
    job = json.loads(line)
    try:
        text = reader.convert(Path(job['source']), Path(job['output']))
        result = {'transcript': text}
    except Exception as exc:
        result = {'error': str(exc)}
    print(json.dumps(result), flush=True)
