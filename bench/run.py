"""Run from the repository root. Keep GPU profiling out of the timed trials."""
import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import platform
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import quality
import speed

RUNS = Path('build/runs')
ARMS = ['oracle', 'layer', 'profile', 'untuned', 'reference-plain', 'bloodflow-plain',
        'bloodflow-mtp', 'reference-mtp']
TUNING = ['TF_WO_SPLIT', 'TF_QWEN4_EXPERT_BLOCKS', 'TF_QWEN4_WIDE_PROMPT']


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load(name):
    return json.loads((RUNS / (name + '.json')).read_bytes())


@contextmanager
def serve(arm, args, log_name=None):
    exe = 'tensorfold-native' if arm.startswith('reference') else 'bloodflow-server'
    command = ['build/bin/' + exe, 'serve', str(args.model), '--name', 'qwen4', '--host', '127.0.0.1',
               '--port', str(args.port), '--context', '8192', '--parallel', '2', '--prompt-cache-gib', '2']
    command += ['--mtp-drafts', '4'] if arm.endswith('-mtp') else ['--no-drafts']
    env = {k: v for k, v in os.environ.items() if not k.startswith(('TF_', 'BF_', 'TENSORFOLD_'))}
    if arm != 'untuned':
        env.update(dict.fromkeys(TUNING, '1'))
    if arm in ('oracle', 'layer'):
        env['BF_TRACE_LAYER'] = '1'
    if arm == 'oracle':
        env['BF_ORACLE'] = '1'
    if arm == 'profile':
        env['TF_QWEN4_PROFILE'] = '8'
    path = RUNS / ((log_name or arm) + '.log')
    print('Starting', arm, flush=True)
    with path.open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 180
            while 'serving qwen4 at http://' not in path.read_text(errors='replace'):
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(path.read_text(errors='replace')[-1500:])
                time.sleep(0.2)
            yield path
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def diagnostic(arm, url, log):
    body = dict(model='qwen4', prompt='The first ten prime numbers are', temperature=0,
                max_tokens=17, ignore_eos=True, return_token_ids=True)
    req = Request(url + '/v1/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urlopen(req, timeout=180) as reply:
        result = json.load(reply)
    prefix = 'qwen4 profile:' if arm == 'profile' else 'bf-layer0 '
    lines = [s.split(prefix)[1].strip() for s in log.read_text().splitlines() if prefix in s]
    if not lines or (arm != 'profile' and len(lines) != 17):
        raise RuntimeError(f'incomplete {arm} trace: {lines}')
    data = {'trace': lines, 'tokens': result['tensorfold']['token_ids']}
    save(RUNS / (arm + '.json'), data)
    print(arm, lines[-1], flush=True)


def measure(arm, args):
    url = f'http://127.0.0.1:{args.port}'
    with serve(arm, args) as log:
        if arm in ('oracle', 'layer', 'profile'):
            return diagnostic(arm, url, log)
        label, _, mode = arm.partition('-')
        subprocess.run([sys.executable, 'bench/speed.py', 'run', '--base', url, '--model', 'qwen4',
                        '--mode', mode or 'plain', '--server-log', str(log), '--label', label,
                        '--tokens', '96', '--prompt-words', '512', '--reps', '3',
                        '--output', str(RUNS / (arm + '.json'))], check=True)
        if mode == 'plain':
            data = quality.run(url, 'qwen4', 42, None if args.full else 28)
            save(RUNS / (label + '-quality.json'), data)
            for name, d in data['datasets'].items():
                print(f"{label} {name}: {d['correct']}/{d['evaluated']}", flush=True)


def compare(args):
    layer = load('layer')
    profile = load('profile')
    if layer != load('oracle') or layer['tokens'] != profile['tokens']:
        raise ValueError('first-layer or greedy token drift')
    left, right = load('reference-quality'), load('bloodflow-quality')
    scores = quality.compare(left, right)
    if any(v['changed_tokens'] or v['changed_predictions'] for v in scores.values()):
        raise ValueError('quality output drift')
    arms = ['reference-plain', 'bloodflow-plain', 'reference-mtp', 'bloodflow-mtp', 'untuned']
    trials = [load(arm) for arm in arms]
    measurements = speed.compare(trials)
    for arm, trial in zip(arms, trials):
        name = trial['label'] + '-' + trial['mode']
        if name != ('untuned-plain' if arm == 'untuned' else arm):
            raise ValueError(f'unexpected receipt: {name} for {arm}')
    for name, score in scores.items():
        score['invalid'] = left['datasets'][name]['invalid']
        score['request_and_token_sha256'] = hashlib.sha256(json.dumps([
            [i['request_sha256'], i['token_ids']] for i in left['datasets'][name]['items']
        ]).encode()).hexdigest()
    summary = {'machine': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
               'macos': platform.mac_ver()[0], 'checkpoint': args.model.name,
               'tensorfold': 'ae383da624835d750abc82bdc3c37031de1b83e8', 'blood': '0.0.25',
               'zig': '0.17.0', 'tuning_except_untuned': TUNING, 'context': 8192, 'parallel': 2,
               'cold_repetitions': trials[0]['reps'], 'output_tokens': trials[0]['tokens'],
               'layer0_matches': len(layer['trace']), 'layer0_traces': layer['trace'],
               'quality_protocol': left['protocol'], 'quality_settings': left['settings'], 'quality': scores,
               'profile': profile['trace'], **measurements}
    save(RUNS / 'summary.json', summary)
    print('Matched first-layer hashes and greedy outputs. Results:', RUNS / 'summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18423)
    parser.add_argument('--full', action='store_true', help='use full quality splits instead of 28 items per test')
    parser.add_argument('--arms', nargs='+', choices=ARMS + ['compare'], default=ARMS + ['compare'])
    args = parser.parse_args()
    if not (args.model / 'config.json').is_file():
        parser.error('--model must be a local Qwen4 TFQ Ultra snapshot')
    RUNS.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        if arm == 'compare':
            compare(args)
        else:
            measure(arm, args)


if __name__ == '__main__':
    main()
