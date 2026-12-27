"""Compare TensorFold graph + Zig adapter and Bloodflow with identical Metal work. No HTTP or tokenizer in the clock."""
import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path
from statistics import median
from types import SimpleNamespace

if __package__:
    from . import protocol, run, speed
else:
    import protocol
    import run
    import speed

ROOT = Path('build/matched')
HOSTS = ('tensorfold', 'bloodflow')
VARIANTS = ('original', 'pair')
MODES = ('plain', 'mtp')
PHASES = ('prefill', 'decode')
WORK = ('commands', 'dispatches', 'copies', 'trace')
require = protocol.require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(model):
    meta = run.metadata(SimpleNamespace(model=model, labels=['bloodflow']))
    meta['checkpoint'] = model.resolve().name
    meta['tensorfold_revision'] = (ROOT / 'upstream/revision').read_text().strip()
    meta['bridge_sha256'] = sha(ROOT / 'device.o')
    meta['hosts'] = {h: sha(ROOT / 'original' / h) for h in HOSTS}
    meta['libraries'] = {v: sha(ROOT / v / 'bloodflow.metallib') for v in VARIANTS}
    require(meta['libraries']['original'] == meta['bloodflow_metallib_sha256'], 'baseline library changed')
    require(len(set(meta['hosts'].values())) == 2 and len(set(meta['libraries'].values())) == 2,
            'host or kernel control missing')
    for h in HOSTS:
        require(sha(ROOT / 'pair' / h) == meta['hosts'][h], 'host changed between variants')
    return meta


def schedule():
    # Reverse host order and kernel order independently; a fresh engine for every launch.
    for mode in MODES:
        order = [(v, h) for v in VARIANTS for h in (HOSTS if v == 'original' else HOSTS[::-1])]
        if mode == 'mtp':
            order.reverse()
        for variant, host in order + order[::-1]:
            yield mode, variant, host


def workload(model, quick, sparse):
    settings = dict(model='qwen4', prompt_words=32 if quick else 512, tokens=9 if quick else 96,
                    reps=2 if quick else 3, cache_probe=True)
    bodies = dict(speed.workload(settings))
    bodies['resume']['max_tokens'] = min(24, settings['tokens'])
    bodies['replay'] = bodies['resume']
    if sparse:
        bodies['sparse'] = dict(prompt='List:\n' + ' red blue green black' * 514, max_tokens=4)
    requests = {}
    for key, body in bodies.items():
        raw = subprocess.check_output([run.BINARIES['bloodflow'], 'tokenize', model, body['prompt']], timeout=60)
        ids = json.loads(raw)
        protocol.token_sha(ids)
        limit = body['max_tokens']
        require(0 < len(ids) <= 8192 - limit, 'invalid context')
        if key == 'sparse':
            require(len(ids) > 2052, 'sparse threshold not crossed')
        requests[key] = (ids, limit)
    return requests


def wire(requests):
    return b''.join(struct.pack(f'<II{len(ids)}I', len(ids), limit, *ids) for ids, limit in requests.values())


def validate(row, length, cached, mode):
    require(len(row['tokens']) == length, 'wrong completion length')
    protocol.token_sha(row['tokens'])
    require(row['cached'] == cached, 'unexpected cache reuse')
    d, a = row['drafted'], row['accepted']
    require(0 <= a <= d and d + a <= length - 1 and
            (d == 0 if mode == 'plain' else length - 1 - d - a <= 1), 'wrong draft policy')
    require(row['elapsed_ns'] >= sum(row[p]['wall_ns'] for p in PHASES), 'invalid elapsed time')
    for phase in PHASES:
        p = row[phase]
        require(0 <= p['submit_wait_ns'] <= p['wall_ns'] and p['cpu_ns'] >= 0, 'invalid host clocks')
        require(p['commands'] >= 0 and p['dispatches'] >= 0 and p['copies'] >= 0 and
                len(p['trace']) == 16 and all(c in '0123456789abcdef' for c in p['trace']), 'bad trace')
        if p['commands']:
            require(p['wall_ns'] > 0 and p['cpu_ns'] > 0, 'missing host timing')
        require(p['gpu_ns'] > 0 if p['commands'] else p['gpu_ns'] == 0, 'missing GPU timestamps')
    require(row['prefill']['commands'] > 0 and (row['decode']['commands'] > 0) == (length > 1),
            'missing device work')
    if mode == 'plain':
        require(row['decode']['commands'] == length - 1, 'expected one target submission per step')


def verify(trials, requests):
    require([(t['mode'], t['variant'], t['host']) for t in trials] == list(schedule()), 'unbalanced trials')
    outputs, work = {}, {}
    for t in trials:
        mode = t['mode']
        require(list(t['samples']) == list(requests), 'missing or reordered samples')
        previous = []
        for key, (ids, length) in requests.items():
            row = t['samples'][key]
            cached = len(previous) if ids[:len(previous)] == previous else 0
            require(bool(cached) == (key in ('resume', 'replay')), f'{key}: unexpected workload overlap')
            previous = ids
            name = f"{mode}/{t['variant']}/{t['host']}/{key}"
            try:
                validate(row, length, cached, mode)
            except ValueError as exc:
                raise ValueError(f'{name}: {exc}') from exc
            require(outputs.setdefault(key, row['tokens']) == row['tokens'], f'{name}: token drift')
            detail = (row['drafted'], row['accepted'], *(row[p][k] for p in PHASES for k in WORK))
            require(work.setdefault((mode, key), detail) == detail, f'{name}: different GPU work or decisions')
        require(t['samples']['resume']['tokens'] == t['samples']['replay']['tokens'], 'prefix replay drift')
    return {key: protocol.token_sha(ids) for key, ids in outputs.items()}


def summarise(trials, requests):
    result = {}
    for mode in MODES:
        result[mode] = {}
        for variant in VARIANTS:
            result[mode][variant] = {}
            for host in HOSTS:
                group = [t for t in trials if (t['mode'], t['variant'], t['host']) == (mode, variant, host)]
                cold = [(len(ids), length, t['samples'][key]) for t in group
                        for key, (ids, length) in requests.items() if key.startswith('cold')]
                metrics = {'samples': len(cold), 'elapsed_ms': median(r['elapsed_ns'] / 1e6 for _, _, r in cold)}
                metrics['end_to_end_tps'] = median(n * 1e9 / r['elapsed_ns'] for _, n, r in cold)
                for phase in PHASES:
                    samples = [(n if phase == 'prefill' else m - 1, r[phase]) for n, m, r in cold]
                    metrics[phase + '_tps'] = median(n * 1e9 / p['wall_ns'] for n, p in samples)
                    for field in ('cpu_ns', 'gpu_ns', 'submit_wait_ns'):
                        metrics[phase + '_' + field[:-3] + '_us_per_token'] = median(p[field] / n / 1e3 for n, p in samples)
                result[mode][variant][host] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--sparse', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = args.output / 'summary.json'
    result.unlink(missing_ok=True)
    meta = identity(args.model)
    requests = workload(args.model, args.quick, args.sparse)
    packet = wire(requests)
    meta.update(input_sha256=hashlib.sha256(packet).hexdigest(), context=8192, window=32, batch=1,
                mtp_depth=1, greedy=True, ignore_eos=True, quick=args.quick, sparse=args.sparse)
    meta['inputs'] = {key: dict(token_count=len(ids), token_sha256=protocol.token_sha(ids), limit=n)
                      for key, (ids, n) in requests.items()}
    protocol.save(args.output / 'requests.json', requests)
    trials = []
    for mode, variant, host in schedule():
        print(len(trials), mode, variant, host, flush=True)
        raw = subprocess.check_output([ROOT / variant / host, args.model, mode], input=packet, timeout=240,
                                      env={k: v for k, v in os.environ.items() if k != 'BF_TRACE'})
        rows = [json.loads(line) for line in raw.splitlines()]
        require(len(rows) == len(requests), 'wrong response count')
        trial = dict(mode=mode, variant=variant, host=host, samples=dict(zip(requests, rows)))
        protocol.save(args.output / f'{len(trials):02d}.json', trial)
        trials.append(trial)
    require(all(meta[k] == v for k, v in identity(args.model).items()), 'artifacts changed during run')
    meta['output_sha256'] = verify(trials, requests)
    meta['medians'] = summarise(trials, requests)
    meta['scope'] = 'Token IDs to generated IDs. Excludes model load, tokenizer, wire decoding and response formatting.'
    meta['control'] = 'Bloodflow Metal ABI. Pinned TensorFold Qwen4 graph with a custom Zig adapter, not its stock server.'
    meta['pair'] = 'Two-row Q8 and BF16 dense tiles instead of four padded rows. All other AIR objects unchanged.'
    meta['build'] = {'blood': '0.0.25 release O3 thin LTO native', 'zig': '0.17.0 ReleaseSafe native',
                     'metal': '-fno-fast-math', 'chip': subprocess.check_output(
                         ['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()}
    meta['timing'] = 'Thread CPU and Metal GPU timestamps overlap submit/wait. Never add these clocks. Cold medians only.'
    for t in trials:
        for row in t['samples'].values():
            del row['tokens']
    protocol.save(result, dict(meta, trials=trials))
    print(json.dumps(meta['medians'], indent=2))


if __name__ == '__main__':
    main()
