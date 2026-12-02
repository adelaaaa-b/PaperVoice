"""Ordered, explicit experiment stages. Showing the plan never runs inference."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MAIN = [
 ['-m','core.cli','prepare-data','--split','test-clean','--speakers-per-sex','10'],
 ['-m','core.cli','evaluate','--manifest','data/manifests/test_mini.csv','--run-dir','outputs/benchmarks/test_mini'],
 ['experiments/main/run_f0_experiment.py'],
 ['manage.py','experiment','main40','prepare'],
 ['manage.py','experiment','main40','run'],
 ['manage.py','experiment','main40','analyze'],
 ['manage.py','experiment','main40','verify'],
]
DEVELOPMENT = [['experiments/bonus/pitch.py'], ['experiments/bonus/pauses.py']]
BONUS = [['manage.py','experiment','risk',s] for s in ['freeze','main','duration','diagnostics','validate','verify']]
BONUS += [['manage.py','experiment','validation',s] for s in ['prepare','generate','transcribe','evaluate','check','verify','followup']]
BONUS += [['manage.py','experiment','ablation',s] for s in ['prepare','generate','transcribe','evaluate','check','cases','verify']]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope',choices=['main','bonus','development','all'])
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    stages={'main':MAIN,'bonus':BONUS,'development':DEVELOPMENT,'all':MAIN+DEVELOPMENT+BONUS}[args.scope]
    for i,stage in enumerate(stages,1):print(f'{i:02d}  python '+ ' '.join(stage),flush=True)
    if not args.run:return
    # Existing evidence is immutable: a full rerun uses a fresh output directory.
    outputs=ROOT/'outputs/benchmarks'
    reserved={'main':['test_mini','f0_snr15_20261029','main40_20261029'],
              'bonus':['bonus_multiutterance_20261103','independent_combo_20261120','final_bonus_supplement_20261120'],
              'development':['pitch_template_20261108_v2','temporal_mitigations_20261118']}
    targets=sum(reserved.values(),[]) if args.scope=='all' else reserved[args.scope]
    occupied=[name for name in targets if (outputs/name).exists()]
    if occupied:raise SystemExit('已有运行目录，请先另行归档；不会覆盖：'+', '.join(occupied))
    if args.scope=='bonus' and not (outputs/'main40_20261029/final_verification.json').is_file():
        raise SystemExit('先完成主实验，再运行加分实验。')
    if shutil.disk_usage(ROOT).free < 12*1024**3:
        raise SystemExit('完整实验运行前至少预留12GiB可用空间，用于新音频、缓存和结果。')
    for name in ['.venv-core/bin/python','.venv-asr/bin/python','.venv-resynthesis/bin/python']:
        if not (ROOT/name).is_file():raise SystemExit('先运行bash tools/setup.sh，缺少：'+name)
    try:
        with urlopen('http://127.0.0.1:8001/readyz',timeout=5) as response:
            if response.status != 200:raise ValueError('ASR not ready')
    except Exception as exc:
        raise SystemExit('请先在另一个终端运行 .venv-asr/bin/python manage.py asr：'+str(exc))
    for scope in ['product','evaluation','data']:
        subprocess.run([sys.executable,'manage.py','resources','--scope',scope,'--verify-only'],cwd=ROOT,check=True)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT)]),PYTHONDONTWRITEBYTECODE='1')
    (ROOT/'reports').mkdir(exist_ok=True)
    for stage in stages:
        subprocess.run([sys.executable,*stage],cwd=ROOT,env=env,check=True)
    print('All requested stages completed and verified.')

if __name__=='__main__':main()
