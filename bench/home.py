"""Build and compare Artery and stock TensorFold on the published Qwen4 prompts."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import context_results
import contexts
from protocol import require


ZIG = '0.17.0'
ZIG_SHA = 'b607e9b9234790a008116ae5bdb71c6243b84b9fb42a53a9e70fde41c06c536a'
RESULTS = Path('results/contexts/m5-max')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def download(url, target, digest, size=None):
    partial = target.with_suffix(target.suffix + '.part')
    if size is not None and partial.exists() and partial.stat().st_size > size:
        partial.unlink()
    if not partial.exists() or partial.stat().st_size != size:
        subprocess.run(['curl', '--proto', '=https', '-fsSL', '--retry', '3', '--connect-timeout', '30',
                        '-C', '-', '-o', partial, url], check=True)
    if (size is not None and partial.stat().st_size != size) or sha256(partial) != digest:
        partial.unlink()
        raise ValueError(f'bad download: {target.name}; retry to download again')
    partial.replace(target)


def prepare_zig():
    if shutil.which('zig') and subprocess.check_output(['zig', 'version'], text=True).strip() == ZIG:
        return
    directory = Path(f'.tools/zig-{ZIG}').resolve()
    if not (directory / 'zig').is_file():
        print(f'Installing Zig {ZIG} locally')
        directory.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
            archive = Path(temp) / 'zig.tar.xz'
            name = f'zig-aarch64-macos-{ZIG}'
            download(f'https://ziglang.org/download/{ZIG}/{name}.tar.xz', archive, ZIG_SHA)
            subprocess.run(['tar', '-xf', archive, '-C', temp], check=True)
            (Path(temp) / name).rename(directory)
    os.environ['PATH'] = str(directory) + os.pathsep + os.environ['PATH']


def checkpoint(pin, supplied):
    repo, revision, files = pin['repo'], pin['revision'], pin['files']
    hub = Path(os.environ.get('HF_HUB_CACHE', Path(os.environ.get('HF_HOME', '~/.cache/huggingface')) / 'hub'))
    cached = hub.expanduser() / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    if supplied:
        root = Path(supplied).expanduser().resolve()
    elif all((cached / name).is_file() for name in files):
        root = cached
    else:
        root = Path('build/models') / revision
        root.mkdir(parents=True, exist_ok=True)
        needed = 0
        for name, (size, _) in files.items():
            if not (root / name).exists():
                partial = root / (name + '.part')
                needed += size - (partial.stat().st_size if partial.exists() else 0)
        require(shutil.disk_usage(root).free >= needed, f'need {needed / 1e9:.1f} GB free for the checkpoint')
        print(f'Model download: {needed / 1e9:.1f} GB remaining')
    print(f'Verifying {repo} at {revision} in {root}')
    for name, (size, digest) in files.items():
        path = root / name
        if not path.is_file() and not supplied and root != cached:
            print(f'Downloading {name} ({size / 1e6:.1f} MB)')
            download(f'https://huggingface.co/{repo}/resolve/{revision}/{name}', path, digest, size)
        else:
            require(path.is_file() and path.stat().st_size == size and sha256(path) == digest,
                    f'missing or incorrect checkpoint file: {path}')
    return root.resolve()


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    subset = p.add_mutually_exclusive_group()
    subset.add_argument('--smoke', action='store_true', help='4K prose, both engines, MTP on')
    subset.add_argument('--plain', action='store_true', help='32K prose and code, MTP off')
    subset.add_argument('--windows', type=int, nargs='+', choices=(32, 64, 128, 256), help='MTP windows in Ki tokens')
    p.add_argument('--model', default=os.environ.get('MODEL'), help='local checkpoint directory (otherwise automatic)')
    p.add_argument('--output', type=Path, help='write or resume a run in this directory')
    p.add_argument('--port', type=int, default=18431)
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535:
        p.error('port must be between 1 and 65535')
    if args.windows and len(set(args.windows)) != len(args.windows):
        p.error('specify each window only once')
    sizes = args.windows or ([4] if args.smoke else [32] if args.plain else [32, 64, 128, 256])
    args.windows = [size * 1024 for size in sizes]
    args.workloads = ['prose'] if args.smoke else ['prose', 'code']
    args.modes = ['plain' if args.plain else 'mtp']
    args.inputs = Path('build/context-inputs')
    args.output = args.output or Path('build/home') / datetime.now().strftime('%Y%m%d-%H%M%S')
    return args


def benchmark(args):
    require(sys.version_info >= (3, 9), 'Python 3.9 or later required')
    for tool in ('make', 'git', 'curl', 'tar', 'shasum', 'xcrun'):
        require(shutil.which(tool), f'missing tool: {tool}')
    for tool in ('metal', 'metallib'):
        require(subprocess.run(['xcrun', '-f', tool], stdout=subprocess.DEVNULL).returncode == 0,
                'select full Xcode and run xcodebuild -downloadComponent MetalToolchain')
    published = json.loads((RESULTS / f'{args.modes[0]}.json').read_text())['config']
    pin = json.loads(Path('tools/checkpoint.json').read_text())
    require(pin['repo'] + '@' + pin['revision'] == published['metadata']['checkpoint'], 'unexpected model pin')
    if args.output.exists() and not (args.output / 'report.json').exists():
        require(not any(args.output.iterdir()), 'choose an empty output directory or an existing benchmark')
    print(f'{len(args.windows) * len(args.workloads) * 2} trials. Results: {args.output}/report.json')
    print('Keep the Mac on AC power, with the lid open. First setup may download 45 GB.')
    prepare_zig()
    subprocess.run(['make', 'all', 'reference'], check=True)
    args.model = checkpoint(pin, args.model)
    report = contexts.execute(args, None if args.smoke else published)
    print('\n'.join(context_results.results(report)))
    require(all(p['first_token_difference'] is None for p in report['pairs']),
            'output tokens differ; inspect the saved results before comparing rates')


if __name__ == '__main__':
    options_for_run = options(sys.argv[1:])
    Path('build').mkdir(exist_ok=True)
    try:
        with Path('build/home.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            benchmark(options_for_run)
    except BlockingIOError:
        sys.exit('Another benchmark holds the lock.')
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Benchmark failed: {exc}')
