"""Compare standalone Blood builds with the same Metal library and deterministic requests."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

if __package__:
    from . import protocol, run, speed
else:
    import protocol
    import run
    import speed


def validate(report, first, same_mode):
    speed.validate(report)
    protocol.require(report['samples'].keys() == first['samples'].keys(), 'different workloads')
    for key, row in report['samples'].items():
        for field in ('request_sha256', 'prompt_token_ids', 'token_ids', 'response', 'cached_tokens'):
            protocol.require(row[field] == first['samples'][key][field], f'{key}: changed {field}')
        for field in ('drafted', 'accepted'):
            protocol.require(row[field] == same_mode['samples'][key][field], f'{key}: changed {field}')
    prefix = report['samples']['prefix']['prompt_tokens']
    protocol.require(report['samples']['resume']['cached_tokens'] == prefix, 'failed prefix replay')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True, help='original executable beside its metallib')
    parser.add_argument('--output', type=Path, default=Path('build/host-runs'))
    parser.add_argument('--port', type=int, default=18423)
    args = parser.parse_args()
    args.labels = ['bloodflow']
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'host.json'
    path.unlink(missing_ok=True)
    builds = dict(baseline=args.baseline, portable=Path(run.BINARIES['bloodflow']),
                  native=Path('build/native/bloodflow'), pgo=Path('build/pgo/bloodflow'))
    meta = run.metadata(args)
    meta['checkpoint'] = args.model.resolve().name
    meta['binary_sha256'] = {name: sha(binary) for name, binary in builds.items()}
    for binary in builds.values():
        protocol.require(sha(binary.with_name('bloodflow.metallib')) == meta['bloodflow_metallib_sha256'],
                         f'different shader library: {binary}')
    meta['workload'] = dict(model='qwen4', prompt_words=512, tokens=96, reps=3, cache_probe=True)
    meta['trials'] = []
    meta['median_tps'] = {}
    first = None
    for mode in ('plain', 'mtp'):
        same_mode = None
        groups = {name: [] for name in builds}
        order = list(builds) if mode == 'plain' else list(reversed(builds))
        for name in order + order[::-1]:
            tag = f"{len(meta['trials']):02d}-{mode}-{name}"
            with run.serve('bloodflow', mode, args, tag, binary=builds[name]) as log:
                report = speed.run(SimpleNamespace(base=f'http://{run.HOST}:{args.port}', label='bloodflow',
                                                   mode=mode, server_log=log, **meta['workload']))
            protocol.save(args.output / f'{tag}.json', report)
            first = first or report
            same_mode = same_mode or report
            validate(report, first, same_mode)
            groups[name].append(report)
            summary = speed.summary(report)
            print(tag, summary, flush=True)
            meta['trials'].append(dict(build=name, **summary, rates=speed.rates([report])))
        meta['median_tps'][mode] = {name: {k: median(v) for k, v in speed.rates(trials).items()}
                                    for name, trials in groups.items()}
    meta['matched_samples'] = {key: {k: row[k] for k in ('request_sha256', 'prompt_sha256', 'token_sha256')}
                               for key, row in first['samples'].items()}
    meta['launches'] = len(meta['trials'])
    protocol.save(path, meta)
    print(json.dumps(meta['median_tps'], indent=2))


if __name__ == '__main__':
    main()
