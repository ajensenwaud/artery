"""Time serial, greedy requests. Server prefill includes token one; decode covers tokens 2..N."""
import argparse
import json
import random
import re
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

if __package__:
    from . import protocol
else:
    import protocol

require = protocol.require
SCHEMA = 'bloodflow-standalone-speed-1'


def draft_source(args):
    if args.label == 'bloodflow':
        return 'MTP' if args.mode == 'mtp' else 'off'
    # The reference can silently fall back to copies even when it has draft counters.
    if not args.server_log:
        require(args.mode == 'plain', 'reference MTP requires --server-log')
        return 'off'
    lines = re.findall(r'serving (.+?) at http://[^/]+:(\d+)/v1 .*?; drafts: ([^;]+); context:',
                       args.server_log.read_text(errors='replace'))
    require(lines, 'no serving line in reference log')
    model, port, source = lines[-1]
    require(model == args.model and int(port) == (urlsplit(args.base).port or 80), 'reference log mismatch')
    return source


def workload(report):
    words, tokens, reps = report['prompt_words'], report['tokens'], report['reps']
    require(words > 0 and tokens >= 2 and 1 <= reps <= 26, 'invalid workload')
    colours = 'red blue gold green black white grey brown silver orange pink purple'.split()
    text = random.Random(42).choices(colours, k=words)
    instruction = '\nWrite a Python function to count these colours, with examples.\n```python\n'
    suffix = ' '.join(text) + instruction

    def request(prompt, n):
        return dict(model=report['model'], prompt=prompt, max_tokens=n, temperature=0, seed=42,
                    ignore_eos=True, return_token_ids=True, stream=False)

    # Same bytes across launches. Each cold trial starts at a different trie root.
    yield 'warmup', request('Write Python to list the first hundred primes.\n```python\n', min(tokens, 8))
    for i in range(reps):
        yield f'cold{i}', request(chr(65 + i) + '\n' + suffix, tokens)
    if report['cache_probe']:
        yield 'prefix', request('0\n' + ' '.join(text[:max(1, words // 2)]), 1)
        yield 'resume', request('0\n' + suffix, tokens)


def run(args):
    report = {'schema': SCHEMA, 'label': args.label, 'mode': args.mode, 'model': args.model,
              'prompt_words': args.prompt_words, 'tokens': args.tokens, 'reps': args.reps,
              'cache_probe': args.cache_probe, 'samples': {}}
    for key, body in workload(report):
        row = protocol.complete(args.base, args.label, body)
        protocol.validate(row, args.label, body, args.mode)
        report['samples'][key] = row
    report['draft_source'] = draft_source(args)
    validate(report)
    return report


def validate(report):
    mode, label = report['mode'], report['label']
    require(report['schema'] == SCHEMA and mode in ('plain', 'mtp') and label in protocol.LABELS,
            'unknown receipt')
    allowed = ('MTP', 'MTP + copies') if mode == 'mtp' else ('off',)
    require(report['draft_source'] in allowed, f'{mode} not verified: {report["draft_source"]}')
    expected = dict(workload(report))
    rows = report['samples']
    require(rows.keys() == expected.keys(), 'incomplete workload')
    first_tokens = set()
    for key, body in expected.items():
        r = rows[key]
        protocol.validate(r, label, body, mode)
        cached = r['cached_tokens']
        ids = r['prompt_token_ids']
        if key == 'resume':
            prefix = rows['prefix']['prompt_token_ids']
            require(ids[:len(prefix)] == prefix, 'wrong cache probe prefix')
            require(cached is None or cached <= len(prefix), 'impossible cache reuse')
        else:
            require(cached in (0, None), f'{key}: unexpected cached_tokens={cached}')
            require(ids[0] not in first_tokens, f'{key}: first token repeated')
            first_tokens.add(ids[0])
        if key.startswith('cold') and mode == 'mtp':
            require(r['drafted'] > 0, f'{key}: no MTP proposals')


def rates(trials):
    cold = [trial['samples'][f'cold{i}'] for trial in trials for i in range(trial['reps'])]
    return {
        'prefill': [r['prompt_tokens'] / r['prefill_s'] for r in cold],
        'decode': [(r['completion_tokens'] - 1) / r['decode_s'] for r in cold],
        'end_to_end': [r['completion_tokens'] / r['seconds'] for r in cold],
    }


def summary(report):
    rows = report['samples']
    cold = [rows[f'cold{i}'] for i in range(report['reps'])]
    return {
        'label': report['label'], 'mode': report['mode'],
        'prompt_tokens': [r['prompt_tokens'] for r in cold],
        **{f'median_{k}_tps': median(v) for k, v in rates([report]).items()},
        'drafted': sum(r['drafted'] for r in cold), 'accepted': sum(r['accepted'] for r in cold),
        'cold_cache_verified': all(r['cached_tokens'] == 0 for r in cold),
        'resumed_tokens': rows.get('resume', {}).get('cached_tokens'),
    }


def compare(reports):
    require(reports, 'no trials')
    results, baselines, comparisons = [], {}, []
    settings = {k: reports[0][k] for k in ('model', 'prompt_words', 'tokens', 'reps', 'cache_probe')}
    for i, report in enumerate(reports):
        validate(report)
        for k, v in settings.items():
            require(report[k] == v, f'different {k}')
        results.append(summary(report))
        key = report['label'], report['mode']
        baselines.setdefault(key, i)

    def diff(left, right):
        a, b = reports[left]['samples'], reports[right]['samples']
        comparisons.append({
            'left_trial': left, 'right_trial': right,
            'changed_prompts': [k for k in a if a[k]['prompt_token_ids'] != b[k]['prompt_token_ids']],
            'changed_tokens': [k for k in a if a[k]['token_ids'] != b[k]['token_ids']],
        })

    for i, report in enumerate(reports):
        label, mode = report['label'], report['mode']
        base = baselines[label, mode]
        if i != base:
            diff(base, i)
        if label == 'bloodflow' and ('reference', mode) in baselines:
            base = baselines['reference', mode]
            diff(base, i)
            results[i]['speedup_vs_reference'] = {
                k: v / results[base][k] for k, v in results[i].items() if k.endswith('_tps')}
        if mode == 'mtp' and (label, 'plain') in baselines:
            diff(baselines[label, 'plain'], i)
    parity = all(not (c['changed_prompts'] or c['changed_tokens']) for c in comparisons)
    return {'workload': settings, 'token_parity': parity if comparisons else None,
            'comparisons': comparisons, 'results': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('run')
    p.add_argument('--base', default='http://127.0.0.1:8080')
    p.add_argument('--model', required=True)
    p.add_argument('--label', choices=protocol.LABELS, default='bloodflow')
    p.add_argument('--mode', choices=('plain', 'mtp'), required=True)
    p.add_argument('--server-log', type=Path, help='current reference startup log (required for reference MTP)')
    p.add_argument('--prompt-words', type=int, default=512)
    p.add_argument('--tokens', type=int, default=96)
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--cache-probe', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    c = commands.add_parser('compare')
    c.add_argument('files', nargs='+', type=Path)
    c.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'run':
        result = run(args)
        result['summary'] = summary(result)
    else:
        result = compare([json.loads(f.read_bytes()) for f in args.files])
    if args.output:
        protocol.save(args.output, result)
    print(json.dumps(result.get('summary', result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
