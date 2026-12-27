"""Show paired context measurements without starting, pausing or changing the sweep."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import contexts, protocol
else:
    import contexts
    import protocol


def results(report):
    cfg, rows = report['config'], report['samples']
    protocol.require(cfg['schema'] == 'artery-context-sweep-1', 'unrecognised context report')
    pairs = contexts.comparisons(rows)
    yield f"{len(rows)}/{cfg['measurements']} runs, {len(pairs)} complete pairs. Rates in tokens/s."
    if report.get('active'):
        yield f"Started {report['active']['started']}: {report['active']['tag']}"
    for tag, error in report['errors'].items():
        yield f'Failed {tag}: {error}'
    yield 'Window Workload Mode    TF fill Art fill   TF dec  Art dec   TF MTP  Art MTP  Output IDs'
    for pair in pairs:
        ctx, task, mode = pair['context'], pair['workload'], pair['mode']
        line = f'{ctx // 1024:>5}K {task:<8} {mode:<5}'
        for metric in ('prefill_tps', 'decode_tps'):
            for label in protocol.LABELS:
                line += f' {pair[metric][label]:8.2f}'
        for label in protocol.LABELS:
            row = rows[f'{ctx}-{task}-{mode}-{label}']
            count = f"{row['accepted']}/{row['drafted']}" if mode == 'mtp' else '-'
            line += f' {count:>7}'
        diff = pair['first_token_difference']
        yield line + ('  match' if diff is None else f"  differ at {diff['index'] + 1}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', nargs='?', type=Path, default=Path('build/context-sweep/report.json'))
    print('\n'.join(results(json.loads(p.parse_args().path.read_text()))))
