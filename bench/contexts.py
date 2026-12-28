"""Full-window cold inference. One fresh, warmed server per engine, workload, draft mode and size."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

if __package__:
    from . import parity, protocol, run
else:
    import parity
    import protocol
    import run

WINDOWS = tuple(1 << n for n in range(15, 21))
REPLY = 128
MODES = ('plain', 'mtp')
ENDINGS = {
    'prose': '\n\nSummarise the most recent events, explaining the characters’ motives and how they relate to the earlier chapters.\n\n',
    'code': '\n\n// Review the preceding code for correctness and performance. List the most important issues and give concrete tests.\n// 1.',
    'agentic': '\nUser: Review the last tool results. Return a JSON object with evidence, remaining questions and the next tool call.\nAssistant: {',
}
require = protocol.require


def prose(directory, sources):
    directory.mkdir(exist_ok=True, parents=True)
    for book, start in [(2600, 'BOOK ONE: 1805'), (145, 'PRELUDE.'), (2701, 'CHAPTER 1.')]:
        path = directory / f'pg{book}.txt'
        url = f'https://www.gutenberg.org/cache/epub/{book}/{path.name}'
        if not path.exists():
            tmp = path.with_suffix('.tmp')
            subprocess.run(['curl', '-fsSL', '--max-time', '120', '--retry', '2', url, '-o', tmp], check=True)
            tmp.replace(path)
        sources[url] = hashlib.sha256(path.read_bytes()).hexdigest()
        book_text = path.read_text(encoding='utf-8-sig')
        _, marker, content = book_text.partition('\n' + start + '\n')
        require(marker, f'unexpected book format: {path}')
        yield content.split('*** END OF THE PROJECT GUTENBERG', 1)[0]


def source_files(root):
    for folder in ('src/families/qwen4', 'src/families/flashnext', 'src/server'):
        for path in sorted((root / folder).glob('*.zig')):
            yield str(path.relative_to(root)), path.read_text()


def transcript(files):
    # Replay-style tool I/O, not a measurement of executing tools or of task success.
    for name, text in files:
        lines = text.splitlines()
        for start in range(0, len(lines), 32):
            chunk = lines[start:start + 32]
            call = dict(name='read_file', arguments=dict(path=name, line=start + 1, count=len(chunk)))
            result = dict(path=name, lines=chunk, more=start + len(chunk) < len(lines))
            yield (f'User: Inspect {name} from line {start + 1}. Check assumptions and missing tests.\n'
                   f'Assistant: {json.dumps(call)}\nTool: {json.dumps(result)}\n')


def tokenize(model, text):
    return json.loads(subprocess.check_output([run.BINARIES['artery'], 'tokenize', model, text], timeout=120))


def corpus(model, texts, count):
    # Stay below the OS argument limit; use the same IDs, not separately tokenized requests.
    ids, pending = [], ''
    for text in texts:
        pending += text + '\n\n'
        while len(pending) >= 32000:
            end = pending.rfind('\n', 16000, 32000) + 1 or 32000
            ids.extend(tokenize(model, pending[:end]))
            if len(ids) >= count:
                return ids[:count]
            pending = pending[end:]
    if pending:
        ids.extend(tokenize(model, pending))
    require(len(ids) >= count, 'not enough source text for the requested window')
    return ids[:count]


def prepare(args, root):
    sources = {}
    texts = {'prose': prose(args.inputs, sources),
             'code': (f'// {name}\n{text}' for name, text in source_files(root)),
             'agentic': transcript(source_files(root))}
    inputs = {}
    for workload in args.workloads:
        ending = tokenize(args.model, ENDINGS[workload])
        tokens = corpus(args.model, texts[workload], max(args.windows) - REPLY - len(ending))
        inputs[workload] = tokens, ending
        print('Prepared', workload, len(tokens) + len(ending), 'prompt tokens', flush=True)
    return inputs, sources


def request(inputs, context, workload):
    tokens, ending = inputs[workload]
    length = context - REPLY - len(ending)
    require(0 < length <= len(tokens), 'invalid prompt span')
    return dict(model='qwen4', prompt=tokens[:length] + ending, max_tokens=REPLY, temperature=0,
                seed=42, ignore_eos=True, return_token_ids=True, stream=False)


def schedule(windows, workloads=ENDINGS, modes=MODES):
    # Alternate launch order; complete a pair before moving to the next cell.
    for i, context in enumerate(windows):
        for j, workload in enumerate(workloads):
            for mode in modes:
                labels = protocol.LABELS if (i + j + MODES.index(mode)) % 2 == 0 else protocol.LABELS[::-1]
                for label in labels:
                    yield context, workload, mode, label


def sample(args, tag, label, mode, body):
    with run.serve(label, mode, args, tag) as log:
        source = parity.startup(log, label, mode, args)
        warm = dict(body, prompt=body['prompt'][:2064], max_tokens=8)
        row = protocol.complete(args.base, label, warm)
        protocol.validate(row, label, warm, mode)
        require(row['cached_tokens'] == 0, 'unexpected warmup hit')
        row = protocol.complete(args.base, label, body, timeout=24 * 3600)
        protocol.validate(row, label, body, mode)
        require(row['prompt_token_ids'] == body['prompt'] and row['cached_tokens'] == 0, 'prompt or cache drift')
        require(row['prompt_tokens'] + row['completion_tokens'] == args.context, 'window not filled')
        require(mode == 'plain' or row['drafted'] > 0, 'no MTP proposals')
    row.pop('prompt_token_ids')
    row.pop('response')
    return dict(row, context=args.context, mode=mode, draft_source=source,
                prefill_tps=row['prompt_tokens'] / row['prefill_s'],
                decode_tps=(row['completion_tokens'] - 1) / row['decode_s'])


def comparisons(samples):
    groups = {}
    for row in samples.values():
        key = row['context'], row['workload'], row['mode']
        groups.setdefault(key, {})[row['label']] = row
    pairs = []
    for (context, workload, mode), rows in groups.items():
        if len(rows) < 2:
            continue
        ref, art = (rows[label] for label in protocol.LABELS)
        for key in ('request_sha256', 'prompt_sha256', 'prompt_tokens', 'completion_tokens'):
            require(ref[key] == art[key], f'pair differs: {key}')
        pair = dict(context=context, workload=workload, mode=mode,
                    first_token_difference=parity.difference(ref['token_ids'], art['token_ids']))
        for metric in ('prefill_tps', 'decode_tps'):
            pair[metric] = {label: row[metric] for label, row in rows.items()}
        pairs.append(pair)
    return pairs


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sweep(args, expected=None):
    meta = run.metadata(args)
    root = Path('build/reference') / meta['reference_revision'] / 'zig'
    inputs, sources = prepare(args, root)
    plan = list(schedule(args.windows, args.workloads, args.modes))
    hashes = {f'{c}-{w}': protocol.token_sha(request(inputs, c, w)['prompt'])
              for c in args.windows for w in args.workloads}
    if expected:
        require(meta['reference_revision'] == expected['metadata']['reference_revision'],
                'TensorFold revision differs from the published build')
        for key, digest in hashes.items():
            require(digest == expected['prompts'].get(key), f'{key}: prompt differs from the published input')
    config = dict(schema='artery-context-sweep-1', metadata=meta, prose=sources, prompts=hashes,
                  windows=args.windows, workloads=args.workloads, modes=args.modes, measurements=len(plan),
                  max_tokens=REPLY, warmup_prompt=2064, warmup_reply=8, parallel=1, prompt_cache=False,
                  mtp_drafts=1, TF_X3_COPY_CAP=0, timer='server prefill through token 1; decode tokens 2..128')
    path = args.output / 'report.json'
    report = json.loads(path.read_text()) if path.exists() else dict(config=config, samples={}, errors={}, started=now())
    require(report['config'] == config, 'benchmark inputs or binaries changed; use a different output directory')
    samples = report['samples']
    for context, workload, mode, label in plan:
        tag = f'{context}-{workload}-{mode}-{label}'
        if tag in samples:
            continue
        args.context = context
        require(run.metadata(args) == meta, 'binaries or model changed during sweep')
        body = request(inputs, context, workload)
        report['active'] = dict(tag=tag, started=now())
        protocol.save(path, report)
        print(now(), 'Starting', tag, flush=True)
        try:
            # On macOS monotonic time stops during sleep, but wall time does not.
            offset = time.time() - time.monotonic()
            result = sample(args, tag, label, mode, body)
            delta = time.time() - time.monotonic() - offset
            require(abs(delta) < 3, f'sleep or clock jump ({delta:.1f}s); rerun to resume')
            require(result['prompt_sha256'] == hashes[f'{context}-{workload}'], 'prompt digest mismatch')
        except (ValueError, RuntimeError, OSError) as exc:
            report['errors'][tag] = str(exc)[:1500]
            print(now(), 'Failed', tag, str(exc)[:320], flush=True)
        else:
            samples[tag] = dict(result, workload=workload, started=report['active']['started'],
                                finished=now(), sleep_delta_s=delta)
            report['errors'].pop(tag, None)
            print(now(), 'Measured', tag, 'prefill %.2f decode %.2f accepted %d/%d' % (
                result['prefill_tps'], result['decode_tps'], result['accepted'], result['drafted']), flush=True)
        report['active'] = None
        report['pairs'] = comparisons(samples)
        protocol.save(path, report)
    require(run.metadata(args) == meta, 'binaries or model changed during sweep')
    require(len(samples) == len(plan), f'incomplete sweep, see {path} and rerun to resume')
    report['finished'] = now()
    protocol.save(path, report)
    print('Complete:', path, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--port', type=int, default=18431)
    p.add_argument('--windows', nargs='+', type=int, choices=WINDOWS, default=list(WINDOWS))
    p.add_argument('--workloads', nargs='+', choices=ENDINGS, default=list(ENDINGS))
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    p.add_argument('--inputs', type=Path, default=Path('build/context-inputs'))
    p.add_argument('--output', type=Path, default=Path('build/context-sweep'))
    args = p.parse_args()
    execute(args)


def execute(args, expected=None):
    for values in (args.windows, args.workloads, args.modes):
        require(len(set(values)) == len(values), 'duplicate benchmark selection')
    args.base = f'http://{run.HOST}:{args.port}'
    args.no_prompt_cache, args.reply_cache, args.mtp_only = True, False, True
    args.labels = protocol.LABELS
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return sweep(args, expected)


if __name__ == '__main__':
    main()
