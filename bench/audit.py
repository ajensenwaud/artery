"""Verify full-run receipts. Only publish scores once both test splits are complete."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from . import protocol, quality
else:
    import protocol
    import quality


require = protocol.require


def load(path):
    return json.loads(path.read_bytes())


def inspect(root, paired, label, complete):
    directory = root / 'receipts' / label
    manifest = load(directory / 'current.json')
    context = manifest['context']
    session = manifest['session']
    require(len(session) == 32 and all(c in '0123456789abcdef' for c in session), 'invalid session')
    require(context['label'] == label and context['limit'] is None and context['split'] == 'test',
            'not a full test split')
    require(context['protocol'] == quality.PROTOCOL and context['sources'] == quality.SOURCES and
            context['settings'] == quality.settings('qwen4', 42), 'different protocol')
    identity = context['identity']
    require(identity['binary'] == paired['binary_sha256'][label] and
            identity['manifest'] == paired['checkpoint_manifest_sha256'], 'different build or checkpoint')
    if label == 'bloodflow':
        require(identity['metallib'] == paired['bloodflow_metallib_sha256'], 'different Metal library')
    else:
        require(identity['environment'] == paired['reference_env'], 'different reference environment')
    report = dict(context, datasets={})
    aggregate = {}
    for name in quality.SOURCES:
        population, questions = quality.selected(name, 42, None)
        folder = directory / session / name
        paths = set(folder.glob('*.json'))
        items = []
        digest = hashlib.sha256()
        for question in questions:
            path = folder / f'{question[0]}.json'
            if path not in paths:
                continue
            paths.remove(path)
            receipt = load(path)
            row = receipt['result']
            require(receipt['sha256'] == protocol.digest([session, name, row]), f'corrupt receipt: {path}')
            quality.check_item(row, question, context['settings'], label)
            digest.update(protocol.encode([row['id'], row['request_sha256'], row['prompt_sha256'],
                                           row['token_sha256'], row['prediction'], row['correct']]))
            items.append(row)
        require(not paths, f'unexpected receipts for {name}')
        print(f'{label} {name}: {len(items)}/{population} verified')
        if complete:
            require(len(items) == population, f'incomplete {label} {name}')
            counts = quality.counts(items, population)
            report['datasets'][name] = dict(counts, items=items)
            aggregate[name] = dict(counts, length_capped=sum(r['finish_reason'] == 'length' for r in items),
                                   receipt_digest=digest.hexdigest())
    return report, aggregate


def audit(root, output, publish):
    paired = load(output / 'paired.json')
    data = {key: paired[key] for key in ('checkpoint', 'model', 'bloodflow_revision', 'reference_revision',
                                        'binary_sha256', 'bloodflow_metallib_sha256', 'checkpoint_manifest_sha256')}
    reports = {}
    for label in protocol.LABELS:
        reports[label], data[label] = inspect(root, paired, label, publish)
    if not publish:
        return
    summary = load(root / 'summary.json')
    for key in ('binary_sha256', 'bloodflow_metallib_sha256', 'checkpoint_manifest_sha256'):
        require(paired[key] == summary[key], f'inconsistent {key}')
    comparison = quality.compare(reports['reference'], reports['bloodflow'])
    require(comparison == summary['quality_comparison'], 'comparison differs from verified receipts')
    data.update(protocol=quality.PROTOCOL, sources=quality.SOURCES, settings=quality.settings('qwen4', 42))
    data['comparison'] = {name: {k: len(v) if isinstance(v, list) else v for k, v in values.items()}
                          for name, values in comparison.items()}
    protocol.save(output / 'quality.json', data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('build/standalone-runs/full'))
    parser.add_argument('--output', type=Path, default=Path('results/standalone/m5-max'))
    parser.add_argument('--publish', action='store_true', help='write aggregate quality.json after full verification')
    args = parser.parse_args()
    audit(args.root, args.output, args.publish)
