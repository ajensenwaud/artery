"""Balance launch order and use fresh processes. This does not run the quality suite."""
import argparse
import hashlib
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import run
import speed


def rates(trials):
    cold = [trial['samples'][f'cold{i}'] for trial in trials for i in range(trial['reps'])]
    return {
        'prefill': [r['prompt_tokens'] / r['prefill_s'] for r in cold],
        'decode': [(r['tokens'] - 1) / r['decode_s'] for r in cold],
    }


def analyse(trials):
    speed.compare(trials)  # recheck token parity, drafts and cache counters in every run
    result = {}
    for mode in ('plain', 'mtp'):
        groups = {name: rates([t for t in trials if t['label'] == name and t['mode'] == mode])
                  for name in ('reference', 'bloodflow')}
        result[mode] = {}
        for metric in ('prefill', 'decode'):
            samples = {name: data[metric] for name, data in groups.items()}
            times = {name: median(values) for name, values in samples.items()}
            result[mode][metric] = {
                'tps': samples, 'median_tps': times,
                'delta_percent': 100 * (times['bloodflow'] / times['reference'] - 1),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--port', type=int, default=18423)
    args = parser.parse_args()
    run.RUNS.mkdir(parents=True, exist_ok=True)
    binaries = {name: hashlib.sha256((Path('build/bin') / name).read_bytes()).hexdigest()
                for name in ('tensorfold-native', 'bloodflow-server')}
    trials = []
    for mode in ('plain', 'mtp'):
        order = ['reference', 'bloodflow'] if mode == 'plain' else ['bloodflow', 'reference']
        for label in order + order[::-1]:
            arm = label + '-' + mode
            with run.serve(arm, args, f'paired-{len(trials)}-{arm}') as log:
                trial = speed.run(SimpleNamespace(
                    base=f'http://127.0.0.1:{args.port}', model='qwen4', mode=mode, label=label,
                    server_log=log, tokens=96, prompt_words=512, reps=3,
                ))
            speed.validate(trial)
            trials.append(trial)
            print(arm, speed.summary(trial)['median_decode_tps'], 'decode tok/s', flush=True)
    summary = analyse(trials)
    run.save(run.RUNS / 'paired.json', {
        'checkpoint': args.model.name, 'tuning': run.TUNING, 'binaries': binaries,
        'token_parity': True, 'summary': summary, 'trials': trials,
    })
    print(summary)


if __name__ == '__main__':
    main()
