import hashlib
import io
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import host, paired, protocol, run, speed
else:
    import host
    import paired
    import protocol
    import run
    import speed


def server(label, mtp, cached=0):
    def post(base, route, body):
        prompt = list(body['prompt'].encode())
        if route == 'tokenize':
            return {'tokens': prompt, 'count': len(prompt)}, 1
        if route != 'completions':
            raise AssertionError(route)
        ids = list(range(body['max_tokens']))
        drafted = len(ids) - 1 if mtp else 0
        hit = cached if body['prompt'].startswith('0\n') and len(ids) > 1 else 0
        response = {
            'choices': [{'text': 'hello', 'finish_reason': 'length'}],
            'usage': {'prompt_tokens': len(prompt), 'completion_tokens': len(ids),
                      'prompt_tokens_details': {'cached_tokens': hit}, 'total_tokens': len(ids) + len(prompt)},
        }
        meta = dict(engine=label, token_ids=ids, sampling='greedy', enable_thinking=False)
        if label == 'reference':
            response['tensorfold'] = dict(meta, drafts=mtp, seconds=2, prefill_seconds=0.25,
                                          token_sha256=protocol.token_sha(ids))
            response['speculative'] = dict(drafted=drafted, accepted=0)
        else:
            response['artery'] = dict(meta, mtp=mtp, drafts=drafted, accepted=0, prompt_token_ids=prompt,
                                         prefill_ns=250000000, decode_ns=2000000000)
        return response, 3
    return post


class SpeedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def benchmark(self, label='artery', mode='plain', source='MTP + copies', cached=6):
        log = self.root / 'server.log'
        if label == 'reference':
            source = source if mode == 'mtp' else 'off'
            log.write_text(f'serving qwen at http://127.0.0.1:8080/v1 (sampling: greedy; drafts: {source}; context: 4096)')
        args = SimpleNamespace(base='http://127.0.0.1:8080', model='qwen', mode=mode, label=label,
                               server_log=log, tokens=8, prompt_words=10, reps=2, cache_probe=True)
        with patch.object(protocol, 'post', side_effect=server(label, mode == 'mtp', cached)) as post:
            report = speed.run(args)
        self.requests = [c.args[2] for c in post.call_args_list if c.args[1] == 'completions']
        return report

    def test_matching_cold_prompts_and_server_timings(self):
        ref = self.benchmark('reference')
        requests = self.requests
        artery = self.benchmark(cached=0)
        self.assertEqual(requests, self.requests)
        self.assertTrue(all(not b['stream'] and b['return_token_ids'] and b['ignore_eos'] and b['temperature'] == 0
                            for b in requests))
        self.assertNotEqual(requests[1]['prompt'][0], requests[2]['prompt'][0])
        self.assertEqual(requests[1]['prompt'][1:], requests[2]['prompt'][1:])
        self.assertTrue(speed.compare([ref, artery])['token_parity'])
        self.assertEqual(speed.summary(ref)['resumed_tokens'], 6)
        self.assertEqual(speed.summary(artery)['resumed_tokens'], 0)
        for r in (ref, artery):
            self.assertEqual(speed.summary(r)['median_prefill_tps'], r['samples']['cold0']['prompt_tokens'] / 0.25)
            self.assertEqual(speed.summary(r)['median_decode_tps'], 3.5)
            self.assertEqual(speed.summary(r)['median_end_to_end_tps'], 8 / 3)

    def test_host_builds_must_match_tokens_drafts_and_prefix(self):
        first = self.benchmark()
        mtp = self.benchmark(mode='mtp')
        for trial in (first, mtp):
            trial['samples']['resume']['cached_tokens'] = trial['samples']['prefix']['prompt_tokens']
        host.validate(mtp, first, mtp)
        for field in ('accepted', 'token_ids', 'cached_tokens'):
            changed = deepcopy(mtp)
            sample = changed['samples']['resume']
            if field == 'token_ids':
                sample[field][1] += 1
                sample['token_sha256'] = protocol.token_sha(sample[field])
            elif field == 'accepted':
                sample[field] += 1
            else:
                sample[field] -= 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                host.validate(changed, first, mtp)

    def test_drift_is_reported_not_discarded(self):
        ref, artery = self.benchmark('reference'), self.benchmark()
        sample = artery['samples']['cold1']
        sample['token_ids'][1] += 1
        sample['token_sha256'] = protocol.token_sha(sample['token_ids'])
        sample['prompt_token_ids'][1] += 1
        sample['prompt_sha256'] = protocol.token_sha(sample['prompt_token_ids'])
        comparison = speed.compare([artery, ref])
        self.assertFalse(comparison['token_parity'])
        self.assertEqual(comparison['comparisons'][0]['changed_tokens'], ['cold1'])
        self.assertEqual(comparison['comparisons'][0]['changed_prompts'], ['cold1'])
        self.assertIsNone(speed.compare([artery])['token_parity'])

    def test_reject_unverified_samples(self):
        mtp = self.benchmark(mode='mtp')
        for key, field, value in [('cold1', 'cached_tokens', 1), ('resume', 'cached_tokens', 10000),
                                  ('cold0', 'token_sha256', 'a' * 64), ('cold1', 'request_sha256', 'x'),
                                  ('cold0', 'drafted', 0), ('cold1', 'accepted', 100),
                                  ('cold0', 'cached_tokens', False), ('cold0', 'decode_s', 0),
                                  ('cold0', 'prefill_s', float('nan')), ('cold0', 'completion_tokens', 7)]:
            bad = deepcopy(mtp)
            bad['samples'][key][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                speed.compare([mtp, bad])
        row = mtp['samples']['cold1']
        row['prompt_token_ids'][0] = mtp['samples']['cold0']['prompt_token_ids'][0]
        row['prompt_sha256'] = protocol.token_sha(row['prompt_token_ids'])
        with self.assertRaisesRegex(ValueError, 'first token repeated'):
            speed.validate(mtp)
        with self.assertRaisesRegex(ValueError, 'not verified'):
            self.benchmark('reference', 'mtp', source='copies only')

    def test_balanced_pairing_and_standalone(self):
        modes = ('plain', 'mtp')
        trials = [self.benchmark(label, mode) for label, mode in paired.schedule(modes, protocol.LABELS)]
        self.assertEqual([t['label'] for t in trials], [
            'reference', 'artery', 'artery', 'reference',
            'artery', 'reference', 'reference', 'artery',
        ])
        result = paired.analyse(trials, modes, protocol.LABELS)
        self.assertEqual(result['summary']['mtp']['decode']['delta_percent'], 0)
        self.assertEqual(len(result['summary']['plain']['decode']['tps']['reference']), 4)
        with self.assertRaisesRegex(ValueError, 'unbalanced'):
            paired.analyse(trials[:-1], modes, protocol.LABELS)
        solo = [t for t in trials if t['label'] == 'artery']
        data = paired.analyse(solo, modes, ('artery',))
        self.assertNotIn('delta_percent', data['summary']['plain']['decode'])

    def test_reference_revision_is_bound_to_the_executable(self):
        ref = self.root / 'tensorfold-native'
        ref.write_bytes(b'upstream')
        (self.root / 'artery.metallib').write_bytes(b'library')
        revision = 'a' * 40
        ref.with_suffix('.revision').write_text(f'{revision} {hashlib.sha256(ref.read_bytes()).hexdigest()}\n')
        args = SimpleNamespace(model=self.root, labels=['reference'])
        with patch.dict(run.BINARIES, reference=ref, artery=self.root / 'artery'):
            self.assertEqual(run.metadata(args)['reference_revision'], revision)
            ref.write_bytes(b'stale')
            with self.assertRaisesRegex(ValueError, 'TensorFold binary changed'):
                run.metadata(args)

    @patch.dict('os.environ', TF_WO_SPLIT='1', TENSORFOLD_TEST='1')
    def test_launch_modes_and_health(self):
        args = SimpleNamespace(model=self.root, port=8000)
        for mode in ('plain', 'mtp'):
            command, env = run.launch('artery', mode, args)
            self.assertIsNone(env)
            self.assertEqual(command, ['build/bin/artery', 'serve', str(self.root), '8000'] +
                             (['mtp'] if mode == 'mtp' else []))
            cmd, env = run.launch('reference', mode, args)
            self.assertEqual(cmd[:3], ['build/bin/tensorfold-native', 'serve', str(self.root)])
            self.assertIn('--no-drafts' if mode == 'plain' else '--mtp-drafts', cmd)
            self.assertFalse(any(k.startswith(('TF_', 'TENSORFOLD_')) for k in env))
        with patch.object(run, 'HTTPConnection') as connection:
            conn = connection.return_value
            conn.getresponse.return_value.status = 503
            self.assertFalse(run.healthy(8000))
            conn.request.assert_called_once_with('GET', '/health')
            conn.getresponse.return_value.status = 200
            self.assertTrue(run.healthy(8000))

    def test_quick_standalone_cli_needs_no_reference_or_datasets(self):
        (self.root / 'config.json').write_text('{}')
        binary = self.root / 'artery'
        binary.write_bytes(b'fake')
        (self.root / 'artery.metallib').write_bytes(b'library')

        @contextmanager
        def serve(label, mode, args, name):
            self.assertEqual(label, 'artery')
            with patch.object(protocol, 'post', side_effect=server(label, mode == 'mtp')):
                yield self.root / name

        argv = ['run.py', '--model', str(self.root), '--quick', '--standalone-only']
        with patch.object(run, 'RUNS', self.root), patch.object(run, 'serve', serve), \
                patch.object(run, 'BINARIES', {'artery': binary}), patch('sys.argv', argv), \
                redirect_stdout(io.StringIO()):
            run.main()
            paired.main()
        for name in ('summary', 'paired'):
            data = json.loads((self.root / 'quick' / f'{name}.json').read_bytes())
            self.assertNotIn('reference_env', data)
            self.assertNotIn('quality', data)
        self.assertEqual(len(data['trials']), 4)
        self.assertEqual(data['trials'][0]['reps'], 2)
        self.assertEqual(data['trials'][0]['tokens'], 8)


if __name__ == '__main__':
    unittest.main()
