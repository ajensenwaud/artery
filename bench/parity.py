"""Compare observable native execution. Even a clean run does not prove equal logits."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import protocol, run, speed
else:
    import protocol
    import run
    import speed

require = protocol.require


def cases(cache, sparse):
    sample = dict(speed.workload(dict(model='qwen4', prompt_words=512, tokens=96, reps=3, cache_probe=True)))
    if cache:
        return dict(prefix=sample['prefix'], resume=sample['resume'], replay=sample['resume'])
    prompts = {f'rows{n}': dict(sample['warmup'], prompt=' blue' * n) for n in (15, 16, 17)}
    prompts.update({k: v for k, v in sample.items() if k.startswith('cold')})
    if sparse:
        prompts['sparse'] = dict(sample['warmup'], prompt='A list of colours:\n' + ' red blue green black' * 514,
                                 max_tokens=4)
    return prompts


def startup(log, label, mode, args):
    text = log.read_text(errors='replace')
    context = getattr(args, 'context', 8192)
    if label == 'reference':
        ready = next((line for line in text.splitlines() if 'ready: model qwen4 ' in line), '')
        require(f'context {context} (--context), 1 lane |' in ready and 'prompt chunks of up to 16 tokens' in text
                and 'lossless:' in ready and ('prompt cache' in ready) == (not args.no_prompt_cache),
                f'unexpected native context, lanes, prompt window or cache: {log}')
    else:
        flags = (f'mtp: {mode == "mtp"}; prompt rows: 16; cache: {not args.no_prompt_cache}; '
                 f'reply cache: {args.reply_cache}').lower()
        require(f'serving qwen4 at {args.base}/v1; context: {context}; {flags}' in text, f'unexpected Artery flags: {log}')
    source = speed.draft_source(SimpleNamespace(label=label, mode=mode, model='qwen4', base=args.base, server_log=log))
    require(source in (('MTP', 'MTP + copies') if mode == 'mtp' else ('off',)), f'wrong draft source: {source}')
    return source


def native_trace(lines, samples):
    # Stock may write the first delivery before closing its final fill event.
    jobs = {}
    for line in lines:
        e = json.loads(line)
        kind, job = e['kind'], e['id']
        require(e['ok'] and kind != 'cancel', 'failed native request')
        if kind == 'submit':
            require(job not in jobs, 'duplicate trace request')
            jobs[job] = dict(submit=e['rows_to'], fill=[], decode=[])
        elif kind in ('fill', 'decode'):
            jobs[job][kind].append((e['rows_from'], e['rows_to']))
    require(len(jobs) == len(samples), 'missing or extra native trace requests')
    for job, row in zip(jobs.values(), samples):
        require(job['submit'] == row['prompt_tokens'], 'trace prompt mismatch')
        # A full replay can restore a pick without executing a single new row.
        for key, start in [('fill', row['cached_tokens'] or 0), ('decode', 0)]:
            row[key] = []
            for i, (a, b) in enumerate(job[key]):
                # fillAt logs its start before the first call restores the snapshot.
                if key == 'fill' and i == 0 and a == 0:
                    a = start
                require(a == start and b >= a, f'noncontiguous {key} trace at {start}: {a}..{b}')
                if b > a:
                    row[key].append(b - a)
                start = b


def trace(label, lines, samples):
    if label == 'reference':
        native_trace(lines, samples)
    else:
        rows = [json.loads(line[6:]) for line in lines if line.startswith('rows: ')]
        require(len(rows) == len(samples), 'missing or extra Artery trace requests')
        for (fill, decode), row in zip(rows, samples):
            row['fill'], row['decode'] = fill, decode
    for row in samples:
        require(all(0 < n <= 16 for n in row['fill']) and all(n > 0 for n in row['decode']), 'invalid row count')
        require(sum(row['fill']) + row['cached_tokens'] == row['prompt_tokens'] and
                sum(row['decode']) == row['completion_tokens'], 'incomplete row trace')


def capture(args, label, mode, cache, prompts):
    name = f'{label}-{mode}-{"cache" if cache else "cold"}'
    if label == 'reference':
        args.row_trace.unlink(missing_ok=True)
    rows = {}
    with run.serve(label, mode, args, name) as log:
        source = startup(log, label, mode, args)
        for key, body in prompts.items():
            row = protocol.complete(args.base, label, body)
            protocol.validate(row, label, body, mode)
            require(row['cached_tokens'] is not None, 'missing cache usage')
            if key in ('resume', 'replay'):
                prefix = rows['prefix']['prompt_token_ids']
                require(row['prompt_token_ids'][:len(prefix)] == prefix and row['cached_tokens'] >= len(prefix),
                        'missing prefix reuse')
            else:
                require(not row['cached_tokens'], 'unexpected reuse in cold run')
            if key.startswith('rows'):
                require(row['prompt_tokens'] == int(key[4:]), 'wrong prompt boundary')
            if key == 'sparse':
                require(row['prompt_tokens'] > 2052, 'sparse threshold not crossed')
            rows[key] = row
    lines = args.row_trace if label == 'reference' else log
    trace(label, lines.read_text().splitlines(), list(rows.values()))
    require(mode == 'plain' or any(r['drafted'] for r in rows.values()), 'no proposals exercised')
    return source, rows


def difference(a, b):
    for i in range(max(len(a), len(b))):
        x, y = a[i] if i < len(a) else None, b[i] if i < len(b) else None
        if x != y:
            return dict(index=i, reference=x, artery=y)
    return None


def compare(a, b):
    require(a['request_sha256'] == b['request_sha256'] and a['prompt_token_ids'] == b['prompt_token_ids'],
            'request or input token mismatch')
    fields = ('cached_tokens', 'fill', 'decode', 'drafted', 'accepted', 'token_ids')
    return dict(request_sha256=a['request_sha256'], prompt_sha256=a['prompt_sha256'], prompt_tokens=a['prompt_tokens'],
                first_token_difference=difference(a['token_ids'], b['token_ids']),
                differences=[k for k in fields if a[k] != b[k]],
                **{label: {k: row[k] for k in fields} for label, row in zip(protocol.LABELS, (a, b))})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('build/parity'))
    p.add_argument('--port', type=int, default=18427)
    p.add_argument('--sparse', action='store_true')
    args = p.parse_args()
    args.labels = protocol.LABELS
    args.base = f'http://{run.HOST}:{args.port}'
    args.output.mkdir(parents=True, exist_ok=True)
    meta = run.metadata(args)
    report = dict(schema='artery-native-parity-1', metadata=dict(meta, checkpoint=args.model.name),
                  context=8192, lanes=1, prompt_window=16, profiles={})
    mismatches = 0
    for name, mode, cache in [('plain', 'plain', False), ('mtp', 'mtp', False),
                              ('cache', 'plain', True), ('mtp-cache', 'mtp', True)]:
        prompts = cases(cache, args.sparse)
        args.no_prompt_cache = not cache
        args.reply_cache = cache
        args.row_trace = (args.output / f'reference-{name}.jsonl').resolve()
        sources, results = {}, {}
        for label in args.labels:
            sources[label], results[label] = capture(args, label, mode, cache, prompts)
        checks = {key: compare(results['reference'][key], results['artery'][key]) for key in prompts}
        command, env = run.launch('reference', mode, args)
        artery, _ = run.launch('artery', mode, args)
        flags = {k: v for k, v in env.items() if k.startswith(('TF_', 'TENSORFOLD_'))}
        flags['TF_LANE_TRACE'] = Path(flags['TF_LANE_TRACE']).name
        report['profiles'][name] = dict(draft_sources=sources, reference_args=command[3:], artery_args=artery[3:],
                                        reference_env=flags, samples=checks)
        for key, check in checks.items():
            print(name, key, check['differences'] or 'observations match', check['first_token_difference'] or '', flush=True)
            mismatches += bool(check['differences'])
    require(meta == run.metadata(args), 'model or binary changed during audit')
    report['mismatched_cases'] = mismatches
    protocol.save(args.output / 'parity.json', report)
    if mismatches:
        raise SystemExit(f'{mismatches} cases differ; see {args.output}/parity.json')


if __name__ == '__main__':
    main()
