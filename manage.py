"""Small, explicit entry point for PaperVoice application and experiments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def execute(args, python=True):
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), env.get('PYTHONPATH', '')])
    command = [sys.executable, *args] if python else args
    return subprocess.call(command, cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(description='PaperVoice')
    sub = parser.add_subparsers(dest='command', required=True)
    serve = sub.add_parser('serve', help='Start the local web application')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8000)
    resources = sub.add_parser('resources', help='Verify or fetch pinned resources')
    resources.add_argument('--scope', choices=['product', 'evaluation', 'data'], default='product')
    resources.add_argument('--verify-only', action='store_true')
    sub.add_parser('asr', help='Start the evaluation-only ASR worker')
    sub.add_parser('test', help='Run unit tests')
    exp = sub.add_parser('experiment', help='List experiments or run one stage')
    exp.add_argument('name', nargs='?')
    exp.add_argument('stage', nargs='?')
    args = parser.parse_args()
    if args.command == 'serve':
        return execute(['-m', 'uvicorn', 'speaker_anon.api:app', '--host', args.host, '--port', str(args.port), '--workers', '1'])
    if args.command == 'resources':
        return execute(['tools/prepare_resources.py', '--scope', args.scope] + (['--verify-only'] if args.verify_only else []))
    if args.command == 'asr':
        return execute(['services/asr_worker.py'])
    if args.command == 'test':
        return execute(['-m', 'pytest', '-q'])
    catalog = json.loads((ROOT / 'experiments/catalog.json').read_text())
    if not args.name:
        for name, item in catalog.items():
            print(f"[{item['group']}] {name}: {item['description']}; stages: {', '.join(item['stages'])}")
        return 0
    if args.name not in catalog:
        parser.error('Unknown experiment; use `experiment` to list names')
    item = catalog[args.name]
    if not args.stage:
        print(json.dumps(item, ensure_ascii=False, indent=2))
        return 0
    if args.stage not in item['stages']:
        parser.error('Unknown stage; available: ' + ', '.join(item['stages']))
    return execute(item['stages'][args.stage])


if __name__ == '__main__':
    raise SystemExit(main())
