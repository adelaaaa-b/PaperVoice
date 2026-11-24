import argparse
import json
from pathlib import Path
from .config import load_config, write_json

def main():
    parser=argparse.ArgumentParser(description="N015 real pretrained inference and fixed evaluation")
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("doctor","download","prepare-data","run-one","evaluate","recompute-metrics"):
        p=sub.add_parser(name)
        p.add_argument("--config",default=None)
        if name=="doctor":p.add_argument("--verify-hashes",action="store_true")
        if name=="download":p.add_argument("--groups",nargs="+",choices=["models","asr","data"],default=["models","asr","data"])
        if name=="prepare-data":
            p.add_argument("--split",choices=["dev-clean","test-clean"],default="test-clean")
            p.add_argument("--speakers-per-sex",type=int,default=10)
        if name=="run-one":
            p.add_argument("--input",required=True)
            p.add_argument("--reference-file")
            p.add_argument("--variant",choices=["both","no_vq","vq48"],default="both")
            p.add_argument("--output-dir")
            p.add_argument("--figures",action="store_true")
            p.add_argument("--no-cache",action="store_true")
        if name=="evaluate":
            p.add_argument("--manifest",required=True)
            p.add_argument("--run-dir")
            p.add_argument("--allow-partial",action="store_true")
        if name=="recompute-metrics":p.add_argument("--run-dir",required=True)
    reader = sub.add_parser("text-resynthesis", help="Transcribe, re-read and convert English speech to voice 6081")
    reader.add_argument("--input", required=True, type=Path)
    reader.add_argument("--output", required=True, type=Path)
    a=parser.parse_args()
    if a.command == "text-resynthesis":
        import subprocess
        import sys
        from .config import ROOT
        script = ROOT / "experiments/text_resynthesis/convert.py"
        return subprocess.call([sys.executable, str(script), str(a.input), str(a.output)])
    c=load_config(a.config)
    def path(s):return Path(c["root"])/s if s else None
    if a.command=="doctor":
        from .doctor import doctor
        r=doctor(c,a.verify_hashes)
        write_json(Path(c["root"])/"reports/doctor.json",r)
        print(json.dumps(r,indent=2));return 0 if r["ready"] else 2
    if a.command=="download":
        from .resources import download
        return int(bool(download(c["root"],a.groups)))
    if a.command=="prepare-data":
        from .dataset import prepare
        print(prepare(c,a.split,a.speakers_per_sex));return 0
    if a.command=="run-one":
        from .pipeline import Engine
        if a.no_cache:c["cache"]=False
        ref=path(a.reference_file).read_text() if a.reference_file else None
        r=Engine(c).run(path(a.input),a.variant,ref,path(a.output_dir),figures=a.figures)
        print(json.dumps({"job_id":r["job_id"],"status":r["status"],"output_dir":str(path(a.output_dir) or Path(c["output_dir"])/"jobs"/r["job_id"]),"errors":r["errors"]},indent=2))
        return 0 if r["status"]=="succeeded" else 2
    if a.command=="evaluate":
        from .benchmark import evaluate
        run,r=evaluate(c,path(a.manifest),path(a.run_dir),a.allow_partial)
        print(json.dumps({"run_dir":str(run),"status":r["status"],"G2_PASS":r["G2_PASS"]},indent=2))
        return 0 if r["status"]=="complete" else 2
    if a.command=="recompute-metrics":
        from .benchmark import recompute
        print(json.dumps(recompute(path(a.run_dir)),indent=2));return 0

if __name__=="__main__":
    raise SystemExit(main())
