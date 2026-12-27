"""Benchmark fresh local servers. --quick runs two short cold trials per engine and mode."""
import argparse
import hashlib
import os
import platform
import shlex
import socket
import subprocess
import time
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import protocol, quality, speed
else:
    import protocol
    import quality
    import speed


RUNS = Path('build/standalone-runs')
BINARIES = {'reference': 'build/bin/tensorfold-native', 'artery': 'build/bin/artery'}
# Let upstream select its stock Metal paths; do not inherit local tuning flags.
REFERENCE_ENV = {}
HOST = '127.0.0.1'


def launch(label, mode, args, *, binary=None):
    command = [str(binary or BINARIES[label]), 'serve', str(args.model)]
    cache = not getattr(args, 'no_prompt_cache', False)
    trace = getattr(args, 'row_trace', None)
    context = getattr(args, 'context', 8192)
    if label == 'artery':
        command += [str(args.port)] + (['mtp'] if mode == 'mtp' else [])
        if context != 8192:
            command += ['--context', str(context)]
        if not cache:
            command.append('--no-prompt-cache')
        elif getattr(args, 'reply_cache', False):
            command.append('--reply-cache')
        if trace:
            command.append('--trace-rows')
        return command, None
    command += ['--name', 'qwen4', '--host', HOST, '--port', str(args.port), '--context', str(context),
                '--parallel', '1', '--prompt-cache-gib', '2' if cache else '0']
    command += ['--mtp-drafts', '1'] if mode == 'mtp' else ['--no-drafts']
    env = {k: v for k, v in os.environ.items() if not k.startswith(('TF_', 'TENSORFOLD_'))}
    if trace:
        env['TF_LANE_TRACE'] = str(trace)
    if mode == 'mtp' and (trace or getattr(args, 'mtp_only', False)):
        env['TF_X3_COPY_CAP'] = '0'  # Keep the one-proposal comparison free of copied continuations.
    return command, dict(env, **REFERENCE_ENV)


def healthy(port):
    conn = HTTPConnection(HOST, port, timeout=2)
    try:
        conn.request('GET', '/health')
        return conn.getresponse().status == 200
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


@contextmanager
def serve(label, mode, args, name, *, binary=None):
    command, env = launch(label, mode, args, binary=binary)
    path = args.output / f'{name}.log'
    with socket.socket() as probe:
        if probe.connect_ex((HOST, args.port)) == 0:
            raise RuntimeError(f'port {args.port} is already occupied')
    prefix = ''.join(f'{k}={shlex.quote(v)} ' for k, v in (env or {}).items()
                     if k.startswith(('TF_', 'TENSORFOLD_')))
    print(prefix + shlex.join(command), flush=True)
    with path.open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                if healthy(args.port):
                    yield path
                    return
                time.sleep(0.2)
            raise RuntimeError(f'startup failed: {path}\n' + path.read_text(errors='replace')[-1500:])
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def metadata(args):
    # A checkpoint snapshot can be shared by both engines. Don't read all its weights into RAM.
    files = []
    for path in sorted(args.model.rglob('*')):
        if path.is_file():
            stat = path.stat()
            files.append([str(path.relative_to(args.model)), str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    binaries = {label: hashlib.sha256(Path(BINARIES[label]).read_bytes()).hexdigest() for label in args.labels}
    library = Path(BINARIES['artery']).with_name('artery.metallib')
    result = {'machine': platform.platform(), 'checkpoint': str(args.model.resolve()),
              'checkpoint_manifest_sha256': protocol.digest(files), 'binary_sha256': binaries,
              'artery_metallib_sha256': hashlib.sha256(library.read_bytes()).hexdigest()}
    if 'reference' in args.labels:
        stamp = Path(BINARIES['reference']).with_suffix('.revision')
        revision, digest = stamp.read_text().split()
        protocol.require(digest == binaries['reference'], 'TensorFold binary changed; rebuild the reference')
        result['reference_revision'] = revision
        result['reference_env'] = REFERENCE_ENV
    return result


def trial(args, label, mode, name):
    with serve(label, mode, args, name) as log:
        report = speed.run(SimpleNamespace(
            base=args.base, model='qwen4', mode=mode, label=label, server_log=log,
            tokens=8 if args.quick else 96, prompt_words=32 if args.quick else 512,
            reps=2 if args.quick else 3, cache_probe=args.cache_probe,
        ))
    protocol.save(args.output / f'{name}.json', report)
    metrics = speed.summary(report)
    print(f"{name}: prefill {metrics['median_prefill_tps']:.2f}, decode {metrics['median_decode_tps']:.2f} tokens/s",
          flush=True)
    return report


def evaluation(args, meta, label):
    name = f'{label}-quality'
    path = args.output / f'{name}.json'
    path.unlink(missing_ok=True)
    identity = {'checkpoint': meta['checkpoint'], 'manifest': meta['checkpoint_manifest_sha256'],
                'binary': meta['binary_sha256'][label]}
    if label == 'reference':
        identity['environment'] = REFERENCE_ENV
    else:
        identity['metallib'] = meta['artery_metallib_sha256']
    batch = 64 if args.full and len(args.labels) > 1 else 0
    turns = quality.rounds(args.base, 'qwen4', 42, None if args.full else args.limit, label,
                           receipts=args.output / 'receipts' / label, identity=identity, resume=args.resume,
                           batch=batch)
    while True:
        if any(meta[key] != value for key, value in metadata(args).items()):
            raise ValueError('checkpoint or build changed during evaluation')
        with serve(label, 'plain', args, name):
            report = next(turns)
        if report is not None:
            break
        yield None
    protocol.save(path, report)
    for dataset, d in report['datasets'].items():
        print(f"{label} {dataset} {d['scope']}: {d['correct']}/{d['evaluated']} ({d['invalid']} invalid)", flush=True)
    yield report


def evaluate_all(args, summary):
    # Keep only one checkpoint resident. A long run leaves recoverable receipts
    # for both engines, even if interrupted well before the first split finishes.
    sessions = {key: evaluation(args, summary, key) for key in reversed(args.labels)}
    reports = {}
    while sessions:
        for label in list(sessions):
            report = next(sessions[label])
            if report is not None:
                reports[label] = report
                del sessions[label]
    return reports


def options(description, paired=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18423)
    parser.add_argument('--standalone-only', '--standalone', action='store_true', help='run Artery alone')
    parser.add_argument('--quick', action='store_true', help='speed only: 32 words, 8 output tokens, 2 repetitions')
    parser.add_argument('--mode', choices=('plain', 'mtp', 'both'), default='both', help='speed modes')
    parser.add_argument('--cache-probe', action='store_true', help='also measure prefix reuse outside cold trials')
    if not paired:
        scope = parser.add_mutually_exclusive_group()
        scope.add_argument('--speed-only', action='store_true')
        scope.add_argument('--quality-only', action='store_true', help='plain greedy chat only')
        size = parser.add_mutually_exclusive_group()
        size.add_argument('--full', action='store_true', help='use both complete test splits')
        size.add_argument('--limit', type=int, help='questions per dataset (default 28)')
        parser.add_argument('--resume', action='store_true', help='reuse validated question receipts for this build')
    args = parser.parse_args()
    if not (args.model / 'config.json').is_file():
        parser.error('--model must be a local Qwen4 model directory')
    if not 1 <= args.port <= 65535:
        parser.error('invalid port')
    args.labels = ('artery',) if args.standalone_only else protocol.LABELS
    args.modes = ('plain', 'mtp') if args.mode == 'both' else (args.mode,)
    args.base = f'http://{HOST}:{args.port}'
    args.output = RUNS / ('quick' if args.quick else 'speed')
    if not paired:
        if args.quick and args.quality_only:
            parser.error('--quick is speed only')
        args.speed_only |= args.quick
        if args.speed_only and (args.full or args.limit is not None or args.resume):
            parser.error('quality options are incompatible with speed-only trials')
        if args.limit is None:
            args.limit = 28
        if not 1 <= args.limit <= 1319:
            parser.error('--limit must be 1 to 1319')
        if not args.speed_only:
            args.output = RUNS / ('full' if args.full else f'sample-{args.limit}')
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def main():
    args = options(__doc__)
    path = args.output / 'summary.json'
    path.unlink(missing_ok=True)
    summary = metadata(args)
    if not args.quality_only:
        trials = []
        for mode in args.modes:
            order = args.labels if mode == 'plain' else args.labels[::-1]
            for label in order:
                trials.append(trial(args, label, mode, f'{label}-{mode}'))
        summary['speed'] = speed.compare(trials)
    if not args.speed_only:
        reports = evaluate_all(args, summary)
        summary['quality_protocol'] = quality.PROTOCOL
        summary['quality_settings'] = quality.settings('qwen4', 42)
        summary['quality'] = {
            label: {name: {k: v for k, v in d.items() if k != 'items'} for name, d in r['datasets'].items()}
            for label, r in reports.items()}
        if 'reference' in reports:
            summary['quality_comparison'] = quality.compare(reports['reference'], reports['artery'])
    protocol.save(path, summary)
    print('Results:', path)


if __name__ == '__main__':
    main()
