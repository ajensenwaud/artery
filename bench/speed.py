"""Benchmark a local TensorFold server. Use --parallel 2 and --no-drafts or --mtp-drafts 4."""

import argparse
import hashlib
import json
import math
import random
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit


def require(ok, message):
    if not ok:
        raise ValueError(message)


def token_sha(ids):
    # TensorFold hashes comma-separated decimal token IDs, not decoded UTF-8.
    require(ids and all(type(i) is int and 0 <= i < 2**32 for i in ids), 'invalid token IDs')
    return hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()


def draft_source(args):
    # The HTTP counters include copied proposals, even if loading the MTP head failed.
    if not args.server_log:
        require(args.mode == 'plain', 'MTP requires --server-log from this server startup')
        return None
    lines = re.findall(r'serving (.+?) at http://[^/]+:(\d+)/v1 .*?; drafts: ([^;]+); context:',
                       args.server_log.read_text(errors='replace'))
    require(lines, 'no TensorFold serving line in --server-log')
    model, port, source = lines[-1]
    require(model == args.model and int(port) == (urlsplit(args.base).port or 80),
            'server log model or port mismatch')
    check_source(args.mode, source)
    return source


def check_source(mode, source):
    allowed = ('MTP', 'MTP + copies') if mode == 'mtp' else (None, 'off')
    require(source in allowed, f'{mode} not verified: server advertised {source}')


def collect(lines, prompt, count, sent):
    ids, usage, runtime, spec = [], {}, {}, {}
    first = last = None
    for line in lines:
        if not line.startswith(b'data:'):
            continue
        now = time.perf_counter()
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        event = json.loads(data)
        if 'error' in event:
            raise ValueError(f"stream error: {event['error']}")
        if event.get('object') == 'tensorfold.token.chunk':
            chunk = event['token_ids']
            require(event['version'] == 1 and event['offset'] == len(ids) and chunk, 'invalid token chunk')
            if first is None:
                require(len(chunk) == 1, 'cannot isolate the first token')
                first = now
            last = now
            ids.extend(chunk)
        usage = event.get('usage') or usage
        runtime = event.get('tensorfold') or runtime
        spec = event.get('speculative') or spec
    else:
        raise ValueError('stream ended before [DONE]')
    require(len(ids) == count == usage['completion_tokens'] and len(prompt) == usage['prompt_tokens'],
            'wrong prompt or completion length')
    require(runtime['sampling'] == 'greedy', 'not a greedy reply')
    require(token_sha(ids) == runtime['token_sha256'], 'token stream SHA-256 mismatch')
    return {
        'prompt_tokens': len(prompt), 'prompt_sha256': token_sha(prompt),
        'tokens': count, 'token_sha256': runtime['token_sha256'],
        'cached_tokens': usage['prompt_tokens_details']['cached_tokens'],
        'first_s': first, 'ttft_s': first - sent, 'decode_s': last - first,
        'prefill_s': runtime.get('prefill_seconds'), 'drafts': runtime['drafts'],
        'drafted': spec.get('drafted'), 'accepted': spec.get('accepted'), 'rounds': spec.get('rounds'),
    }


def run(args):
    server = urlsplit(args.base)
    require(server.scheme == 'http' and server.hostname in ('localhost', '127.0.0.1', '::1')
            and server.path in ('', '/'), '--base must be a local HTTP server root')
    source = draft_source(args)

    def post(path, body, gate=None):
        conn = HTTPConnection(server.hostname, server.port, timeout=1800)
        try:
            data = json.dumps({'model': args.model, **body}).encode()
            if gate:
                gate.wait(timeout=30)
            sent = time.perf_counter()
            conn.request('POST', '/v1/' + path, data, {'Content-Type': 'application/json'})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f'HTTP {response.status}: {response.read(512)!r}')
            if path == 'tokenize':
                return json.load(response)['tokens']
            return collect(response, body['prompt'], body['max_tokens'], sent)
        finally:
            conn.close()

    def stream(prompt, tokens, salt=None, gate=None):
        return post('completions', {
            'prompt': prompt, 'temperature': 0, 'seed': 42, 'ignore_eos': True,
            'max_tokens': tokens, 'cache_salt': salt or secrets.token_hex(16), 'stream': True,
            'stream_options': {'include_usage': True, 'tensorfold_token_stream_version': 1},
        }, gate)

    rng = random.Random(42)
    words = 'red blue gold green black white grey brown silver orange pink purple'.split()
    text = ' '.join(rng.choices(words, k=args.prompt_words))
    text += '\nWrite a Python function to count these colours, with examples.\n```python\n'
    prompt = post('tokenize', {'prompt': text})
    probes = [post('tokenize', {'prompt': s}) for s in (
        'Explain how a steam engine works in three steps.\n1.',
        'Write Python to list the first hundred prime numbers.\n```python\n')]
    n = min(32, args.tokens)
    # Solo controls also warm the engine. Only the prefix and resume share a cache namespace.
    rows = {f'solo{i}': stream(p, n) for i, p in enumerate(probes)}
    for i in range(args.reps):
        rows[f'cold{i}'] = stream(prompt, args.tokens)
    salt = secrets.token_hex(16)
    rows['prefix'] = stream(prompt[:len(prompt) // 2], 1, salt)
    rows['resume'] = stream(prompt, args.tokens, salt)
    gate = threading.Barrier(2)
    with ThreadPoolExecutor(2) as pool:
        pair = [pool.submit(stream, p, n, gate=gate) for p in probes]
        rows.update({f'pair{i}': f.result() for i, f in enumerate(pair)})
    return {'schema': 'bloodflow-speed-1', 'label': args.label, 'mode': args.mode,
            'draft_source': source, 'model': args.model, 'prompt_words': args.prompt_words,
            'tokens': args.tokens, 'reps': args.reps, 'samples': rows}


def validate(report):
    """Recheck raw receipts on comparison; don't trust a saved summary or success flag."""
    mode, source = report['mode'], report['draft_source']
    require(report['schema'] == 'bloodflow-speed-1' and mode in ('plain', 'mtp'), 'unknown receipt')
    check_source(mode, source)
    rows, n, reps = report['samples'], report['tokens'], report['reps']
    require(reps >= 1 and n >= 2 and report['prompt_words'] > 0, 'invalid workload')
    expected = {f'cold{i}': n for i in range(reps)}
    expected.update(prefix=1, resume=n)
    expected.update({k: min(32, n) for k in ('solo0', 'solo1', 'pair0', 'pair1')})
    require(rows.keys() == expected.keys(), 'incomplete workload')
    fingerprints = {}
    for key, count in expected.items():
        r = rows[key]
        cached = r['cached_tokens']
        require(type(cached) is int, f'{key}: no cached_tokens evidence')
        reuse = 0 < cached <= rows['prefix']['prompt_tokens'] if key == 'resume' else cached == 0
        require(reuse, f'{key}: unexpected cached_tokens={cached}')
        require(r['tokens'] == count and r['prompt_tokens'] > 0, f'{key}: wrong token count')
        for k in ('ttft_s', 'decode_s') if count > 1 else ('ttft_s',):
            require(math.isfinite(r[k]) and r[k] > 0, f'{key}: invalid {k}')
        d, a = r['drafted'], r['accepted']
        require(r['drafts'] is (mode == 'mtp') and type(d) is int and type(a) is int
                and 0 <= a <= d and (mode == 'mtp' or d == 0), f'{key}: invalid {mode} draft evidence')
        for k in ('prompt_sha256', 'token_sha256'):
            require(isinstance(r[k], str) and re.fullmatch('[0-9a-f]{64}', r[k]), f'{key}: invalid {k}')
        fingerprints[key] = (r['prompt_tokens'], r['prompt_sha256'], r['token_sha256'])
    controls = {f'cold{i}': 'cold0' for i in range(1, reps)}
    controls.update(resume='cold0', pair0='solo0', pair1='solo1')
    for key, ref in controls.items():
        require(fingerprints[key] == fingerprints[ref], f'{key}: token mismatch vs {ref}')
    require(rows['prefix']['prompt_tokens'] == rows['cold0']['prompt_tokens'] // 2, 'wrong prefix cut')
    require(rows['solo0']['prompt_sha256'] != rows['solo1']['prompt_sha256'], 'identical probes')
    cold = [rows[f'cold{i}'] for i in range(reps)]
    if mode == 'mtp':
        require(all(r['drafted'] > 0 for r in cold) and any(r['accepted'] for r in cold),
                'no verified draft work on cold samples')
    return fingerprints


def summary(report):
    rows = report['samples']
    cold = [rows[f'cold{i}'] for i in range(report['reps'])]
    pair = [rows['pair0'], rows['pair1']]
    first = [r['first_s'] for r in pair]
    last = [r['first_s'] + r['decode_s'] for r in pair]
    overlap = max(0, min(last) - max(first))
    prefill = [r['prefill_s'] for r in cold]
    return {
        'prompt_tokens': cold[0]['prompt_tokens'],
        'median_ttft_s': median(r['ttft_s'] for r in cold),
        'median_prompt_ttft_tps': median(r['prompt_tokens'] / r['ttft_s'] for r in cold),
        'median_prefill_tps': (median(r['prompt_tokens'] / r['prefill_s'] for r in cold)
                               if all(t and t > 0 and math.isfinite(t) for t in prefill) else None),
        'median_decode_tps': median((r['tokens'] - 1) / r['decode_s'] for r in cold),
        'drafted': sum(r['drafted'] for r in cold), 'accepted': sum(r['accepted'] for r in cold),
        'resumed_tokens': rows['resume']['cached_tokens'],
        'pair_decode_overlap_s': overlap,
        'pair_decode_tps': (sum(r['tokens'] - 1 for r in pair) / (max(last) - min(first))
                            if overlap else None),
    }


def compare(reports):
    require(len(reports) >= 2, 'compare needs two or more receipts')
    results, baselines = [], {}
    reference = None
    for report in reports:
        for k in ('model', 'prompt_words', 'tokens', 'reps'):
            require(report[k] == reports[0][k], f'different {k}')
        observed = validate(report)
        if reference is None:
            reference = observed
        for key, value in observed.items():
            require(value == reference[key], f"{report['label']} {report['mode']} {key}: token mismatch")
        metrics = summary(report)
        base = baselines.setdefault(report['mode'], metrics)
        ratio = {k: v / base[k] for k, v in metrics.items() if k.endswith('_tps') and v and base[k]}
        results.append({'label': report['label'], 'mode': report['mode'], **metrics,
                        'speedup_vs_first_same_mode': ratio})
    return {'token_parity': True, 'results': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('run')
    p.add_argument('--base', default='http://127.0.0.1:8080')
    p.add_argument('--model', required=True)
    p.add_argument('--label', default='')
    p.add_argument('--mode', choices=('plain', 'mtp'), required=True)
    p.add_argument('--server-log', type=Path, help='current native startup log (required for MTP)')
    p.add_argument('--prompt-words', type=int, default=512, help='fixture words before the fixed instruction')
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--output', type=Path, required=True)
    c = commands.add_parser('compare', help='require parity across all builds and modes')
    c.add_argument('files', nargs='+', type=Path)
    c.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            require(args.tokens >= 2 and args.reps > 0 and args.prompt_words > 0,
                    'need at least 2 tokens, 1 repetition and 1 prompt word')
            result = run(args)
            validate(result)
            result['summary'] = summary(result)
        else:
            result = compare([json.loads(f.read_bytes()) for f in args.files])
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(result.get('summary', result), indent=2, allow_nan=False))
    except (ValueError, OSError, HTTPException, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
