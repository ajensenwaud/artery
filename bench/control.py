"""Time only the host switch in one instrumented TensorFold executable. Not native Artery results."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch

import contexts
import home
import parity
import protocol
import run
from protocol import require


BUILD = Path('build/control')
BINARY = BUILD / 'bin/control'
HOSTS = ('zig', 'blood')
WINDOWS = (32768, 65536, 131072)
WORKLOADS = ('prose', 'code')
PIN = 'ea4b16a53f07c0dd73359d3e87319e9beb49281e'
SCOPE = ('Blood vs Zig graph traversal, prompt cuts, chain acceptance and recurrent frame selection. '
         'Shared TensorFold Metal operators, server, caches and MTP machinery; one executable, common callback ABI.')


def plan():
    # Do not infer the requested matrix from the larger historical report.
    for i, size in enumerate(WINDOWS):
        for j, task in enumerate(WORKLOADS):
            yield size, task, 'mtp', HOSTS if (i + j) % 2 == 0 else HOSTS[::-1]


def receipts(text, host, count):
    lines = re.findall(r'^control host=.*$', text, re.M)
    require(len(lines) == count, f'{host}: missing Metal traces: {len(lines)}/{count}')
    out = []
    for line in lines:
        fields = dict(pair.split('=') for pair in line.split()[1:])
        require(fields.pop('host') == host, 'wrong host selected')
        row = {k: int(v) if k != 'trace' else v for k, v in fields.items()}
        require(row['unknown'] == 0 and row['targets'] > 0 and row['grids'] > 0 and
                row['commits'] > 0 and len(row['trace']) == 16, f'unsupported or empty trace: {row}')
        out.append(row)
    return out


def equal(left, right, trace=True):
    keys = ['request_sha256', 'prompt_sha256', 'prompt_tokens', 'token_ids', 'completion_tokens',
            'cached_tokens', 'mtp', 'accepted', 'drafted', 'finish_reason']
    if trace:
        keys += ['metal']
    for key in keys:
        require(left[key] == right[key], f'{key} mismatch: {left[key]} vs {right[key]}')


def trial(args, host, mode, tag, requests, *, gate=False):
    binary = run.BINARIES['reference'] if host == 'native' else BINARY
    args.row_trace = args.output / (tag + '.rows') if gate else None
    if gate:
        args.row_trace.unlink(missing_ok=True)
    rows = []
    start = contexts.now()
    offset = time.time() - time.monotonic()
    with patch.dict(os.environ, ARTERY_HOST=host), run.serve('reference', mode, args, tag, binary=binary) as log:
        parity.startup(log, 'reference', mode, args)
        for body in requests:
            row = protocol.complete(args.base, 'reference', body, timeout=6 * 3600)
            protocol.validate(row, 'reference', body, mode)
            require(row['cached_tokens'] == 0 and row['prompt_token_ids'] == body['prompt'], 'cache or input drift')
            require(mode != 'mtp' or row['drafted'] > 0, 'inactive MTP')
            row.pop('prompt_token_ids')
            row.pop('response')
            row['prefill_tps'] = row['prompt_tokens'] / row['prefill_s']
            row['decode_tps'] = (row['completion_tokens'] - 1) / row['decode_s']
            rows.append(row)
    delta = time.time() - time.monotonic() - offset
    require(abs(delta) < 3, f'{tag}: sleep or wall-clock change ({delta:.2f}s); rerun to resume')
    if host != 'native':
        for row, receipt in zip(rows, receipts(log.read_text(), host, len(rows))):
            require((receipt['drafts'] > 0) == (mode == 'mtp'), 'draft graph bypass')
            row['metal'] = receipt
    if gate:
        parity.trace('reference', args.row_trace.read_text().splitlines(), rows)
    return dict(host=host, started=start, finished=contexts.now(), mode=mode, context=args.context,
                sleep_delta_s=delta, rows=rows)


def gate(args, inputs):
    # The separate, unmodified native server checks the original scheduler in the
    # instrumented binary. Compare real dispatches on both sides of the sparse cut.
    args.context = 4096
    requests = []
    for length, task in [(17, 'code'), (2065, 'prose')]:
        body = contexts.request(inputs, args.windows[0], task)
        requests.append(dict(body, prompt=body['prompt'][:length], max_tokens=12))
    evidence = {}
    for mode in ('plain', 'mtp'):
        for host in ('native', 'stock', *HOSTS):
            tag = f'gate-{mode}-{host}'
            result = trial(args, host, mode, tag, requests, gate=True)
            evidence[tag] = result
            protocol.save(args.output / (tag + '.json'), result)
            for i, row in enumerate(result['rows']):
                native = evidence[f'gate-{mode}-native']['rows'][i]
                equal(row, native, trace=False)
                require((row['fill'], row['decode']) == (native['fill'], native['decode']), 'lane schedule drift')
                if host in HOSTS:
                    equal(row, evidence[f'gate-{mode}-stock']['rows'][i])
            print('Gate passed:', tag, flush=True)
    return evidence


def on_ac():
    return 'AC Power' in subprocess.check_output(['pmset', '-g', 'batt'], text=True).splitlines()[0]


def require_power(wait):
    if on_ac():
        return
    require(wait, 'Plug in the Mac for timed trials, then rerun. No battery timings accepted.')
    print('Waiting for AC power; no inference running.', flush=True)
    # A tty flushes pmset on each power-source change, including after lid sleep.
    reader, writer = os.openpty()
    with os.fdopen(reader, 'r') as events, os.fdopen(writer, 'w') as tty:
        with subprocess.Popen(['pmset', '-g', 'pslog'], stdout=tty) as proc:
            tty.close()
            try:
                for line in events:
                    if 'AC Power' in line and on_ac():
                        return
            finally:
                proc.terminate()
    raise RuntimeError('power-change monitor stopped')


def identity(args):
    meta = run.metadata(args)
    require(meta['reference_revision'] == PIN, 'wrong TensorFold revision')
    # Artery supplies tokenization only. Both timed hosts run this exact executable.
    return dict(scope=SCOPE, metadata=meta, control_sha256=home.sha256(BINARY),
                sources=(BUILD / 'SHA256SUMS').read_text(), runner_sha256=home.sha256(Path(__file__)),
                windows=list(WINDOWS), workloads=list(WORKLOADS), mtp_drafts=1, measurements=12,
                parallel=1, cache=False, max_tokens=128, warmup=[2064, 8], TF_X3_COPY_CAP=0)


def run_all(args):
    subprocess.run(['shasum', '-a', '256', '-c', BUILD / 'SHA256SUMS'], check=True)
    reference = json.loads((home.RESULTS / 'mtp.json').read_text())['samples']
    args.windows = WINDOWS
    args.workloads = WORKLOADS
    args.labels = protocol.LABELS
    args.no_prompt_cache = args.mtp_only = True
    args.reply_cache = False
    args.base = f'http://{run.HOST}:{args.port}'
    args.inputs = Path('build/context-inputs')
    args.model = home.checkpoint(json.loads(Path('tools/checkpoint.json').read_text()), args.model)
    config = identity(args)
    inputs, _ = contexts.prepare(args, Path('build/reference') / PIN / 'zig')
    trials = list(plan())
    for c, w, m, _ in trials:
        req = contexts.request(inputs, c, w)
        orig = reference[f'{c}-{w}-{m}-reference']
        require(protocol.digest(req) == orig['request_sha256'], f'{c}-{w}: wrong input')
    path = args.output / 'report.json'
    if path.exists():
        r = json.loads(path.read_text())
        require(r['config'] == config, 'build or input drift: choose a new output directory')
    else:
        proofs = gate(args, inputs)
        r = dict(config=config, gate=proofs, samples={}, pairs={}, started=contexts.now())
        protocol.save(path, r)
    if args.gate_only:
        return
    for c, w, m, hosts in trials:
        args.context = c
        key = f'{c}-{w}-{m}'
        body = contexts.request(inputs, c, w)
        warm = dict(body, prompt=body['prompt'][:2064], max_tokens=8)
        for host in hosts:
            tag = f'{key}-{host}'
            if tag in r['samples']:
                continue
            require_power(args.wait_ac)
            require(identity(args) == config, 'binary or checkpoint changed')
            print(contexts.now(), 'Starting', tag, flush=True)
            r['active'] = tag
            protocol.save(path, r)
            result = trial(args, host, m, tag, [warm, body])
            require(on_ac(), 'power disconnected; discard this measurement and resume on AC')
            row = result['rows'][-1]
            equal(row, reference[key + '-reference'], trace=False)
            r['samples'][tag] = result
            r['active'] = None
            protocol.save(path, r)
            print(contexts.now(), 'Measured', tag, 'prefill %.2f decode %.2f' % (row['prefill_tps'], row['decode_tps']), flush=True)
        zig, blood = [r['samples'][key + '-' + h]['rows'] for h in HOSTS]
        for i in (0, 1):
            equal(zig[i], blood[i])
        r['pairs'][key] = {h: [row['prefill_tps'], row['decode_tps']] for h, row in zip(HOSTS, (zig[1], blood[1]))}
        protocol.save(path, r)
        print('Verified pair', key, r['pairs'][key], flush=True)
    require(identity(args) == config and len(r['pairs']) == 6 and len(r['samples']) == 12, 'incomplete control')
    r['finished'] = contexts.now()
    protocol.save(path, r)
    print('Complete:', path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=os.environ.get('MODEL'))
    p.add_argument('--port', type=int, default=18445)
    p.add_argument('--output', type=Path, default=BUILD / 'runs')
    p.add_argument('--gate-only', action='store_true')
    p.add_argument('--wait-ac', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (BUILD / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_all(args)
