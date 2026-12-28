"""Validate and display paired results from control/benchmark.sh, not the native engine comparison."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import control
import protocol
from protocol import require


def validate_trial(trial, host, mode, context, requests):
    require((trial['host'], trial['mode'], trial['context']) == (host, mode, context), 'wrong trial identity')
    require(len(trial['rows']) == len(requests) and abs(trial['sleep_delta_s']) < 3, 'interrupted trial')
    for (n, out), row in zip(requests, trial['rows']):
        require(row['prompt_tokens'] == n and row['completion_tokens'] == len(row['token_ids']) == out,
                'wrong prompt or completion length')
        require(row['token_sha256'] == protocol.token_sha(row['token_ids']) and row['finish_reason'] == 'length',
                'invalid completion')
        require(row['cached_tokens'] == 0 and row['mtp'] == (mode == 'mtp') and
                (row['drafted'] > 0) == row['mtp'] and 0 <= row['accepted'] <= row['drafted'], 'cache or draft drift')
        require(row['prefill_s'] > 0 and row['decode_s'] > 0 and row['prefill_tps'] == n / row['prefill_s']
                and row['decode_tps'] == (out - 1) / row['decode_s'], 'inconsistent rates')
        if host != 'native':
            metal = row['metal']
            require(metal['unknown'] == 0 and metal['targets'] > 0 and (metal['drafts'] > 0) == row['mtp']
                    and metal['grids'] > 0 and metal['commits'] > 0, 'incomplete Metal receipt')


def validate(r, reference):
    cfg = r['config']
    require(cfg['windows'] == list(control.WINDOWS) and cfg['workloads'] == list(control.WORKLOADS)
            and cfg['measurements'] == 12 and cfg['parallel'] == cfg['mtp_drafts'] == 1
            and cfg['TF_X3_COPY_CAP'] == 0 and cfg['cache'] is False and cfg['max_tokens'] == 128
            and cfg['metadata']['reference_revision'] == control.PIN, 'unexpected configuration')
    for mode in ('plain', 'mtp'):
        for host in ('native', 'stock', *control.HOSTS):
            trial = r['gate'][f'gate-{mode}-{host}']
            validate_trial(trial, host, mode, 4096, [(17, 12), (2065, 12)])
            for i, row in enumerate(trial['rows']):
                native = r['gate'][f'gate-{mode}-native']['rows'][i]
                control.equal(row, native, trace=False)
                require(row['fill'] == native['fill'] and row['decode'] == native['decode'], 'lane mismatch')
                if host in control.HOSTS:
                    control.equal(row, r['gate'][f'gate-{mode}-stock']['rows'][i])
    expected = set()
    pairs = {}
    for c, w, mode, hosts in control.plan():
        key = f'{c}-{w}-{mode}'
        for host in hosts:
            tag = key + '-' + host
            expected.add(tag)
            if tag not in r['samples']:
                continue
            sample = r['samples'][tag]
            validate_trial(sample, host, mode, c, [(2064, 8), (c - 128, 128)])
            control.equal(sample['rows'][1], reference[key + '-reference'], trace=False)
        if key not in r['pairs']:
            continue
        first, last = [r['samples'][key + '-' + h] for h in hosts]
        require(datetime.fromisoformat(first['finished']) <= datetime.fromisoformat(last['started']), 'overlap')
        for a, b in zip(first['rows'], last['rows']):
            control.equal(a, b)
        pairs[key] = {s['host']: [s['rows'][1][k] for k in ('prefill_tps', 'decode_tps')] for s in (first, last)}
    require(set(r['samples']) <= expected and r['pairs'] == pairs, 'unexpected trial or rate')
    if 'finished' in r:
        require(len(pairs) == 6 and len(r['samples']) == 12 and not r['active'], 'missing measurements')
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path, nargs='?', default=control.BUILD / 'runs/report.json')
    p.add_argument('--export', type=Path, help='write a portable copy of a completed report')
    args = p.parse_args()
    r = json.loads(args.path.read_text())
    previous = json.loads((control.home.RESULTS / 'mtp.json').read_text())
    pairs = validate(r, previous['samples'])
    print(r['config']['scope'])
    print(f"{len(r['samples'])}/12 timed trials. Active: {r.get('active') or 'none'}")
    print('Window  Input    Zig fill  Blood fill   Zig dec  Blood dec   MTP   Metal grids')
    for key, values in pairs.items():
        size, task, _ = key.split('-')
        t = r['samples'][key + '-zig']['rows'][1]
        z, b = values['zig'], values['blood']
        print(f"{int(size)//1024:>5}K  {task:<6} {z[0]:9.2f} {b[0]:11.2f} {z[1]:9.2f} {b[1]:10.2f}  "
              f"{t['accepted']:2}/{t['drafted']:2}  {t['metal']['grids']:12,}")
    if args.export:
        require('finished' in r and args.path.resolve() != args.export.resolve(), 'export only completed runs to a new path')
        r['config']['metadata']['checkpoint'] = previous['config']['metadata']['checkpoint']
        protocol.save(args.export, r)


if __name__ == '__main__':
    main()
