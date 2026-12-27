import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import speed
else:
    import speed


def stream(ids, prompt_len, cached=0, mtp=False):
    spec = {'drafted': len(ids) - 1 if mtp else 0, 'accepted': int(mtp and len(ids) > 1), 'rounds': 2}
    events = [
        {'object': 'tensorfold.token.chunk', 'version': 1, 'offset': 0, 'token_ids': ids[:1]},
        {'choices': [{'text': 'decoded text is not token evidence'}]},
        {'object': 'tensorfold.token.chunk', 'version': 1, 'offset': 1, 'token_ids': ids[1:]},
        {'tensorfold': {'sampling': 'greedy', 'drafts': mtp, 'prefill_seconds': 0.25,
                        'token_sha256': speed.token_sha(ids)}, 'speculative': spec},
        {'usage': {'completion_tokens': len(ids), 'prompt_tokens': prompt_len,
                   'prompt_tokens_details': {'cached_tokens': cached}}},
    ]
    if len(ids) == 1:
        del events[2]
    return [b'data: ' + json.dumps(e).encode() + b'\n' for e in events] + [b'data: [DONE]\n']


class SpeedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def benchmark(self, mode='plain', source='MTP + copies'):
        requests, cache = [], {}

        class Native:
            def __init__(self, host, port, timeout):
                pass

            def request(self, method, path, data, headers):
                body = json.loads(data)
                prompt = body['prompt']
                if path == '/v1/tokenize':
                    data = json.dumps({'tokens': list(prompt.encode())}).encode()
                else:
                    requests.append(body)
                    salt = body['cache_salt']
                    prefix = cache.get(salt, [])
                    cached = len(prefix) if prompt[:len(prefix)] == prefix else 0
                    cache[salt] = prompt
                    ids = list(range(body['max_tokens']))
                    data = b''.join(stream(ids, len(prompt), cached, mode == 'mtp'))
                self.response = io.BytesIO(data)
                self.response.status = 200

            def getresponse(self):
                return self.response

            def close(self):
                self.response.close()

        path = self.root / mode
        log = self.root / 'server.log'
        args = ['run', '--mode', mode, '--model', 'qwen', '--output', str(path),
                '--tokens', '8', '--prompt-words', '10', '--reps', '2']
        if mode == 'mtp':
            log.write_text(f'serving qwen at http://127.0.0.1:8080/v1 (sampling: greedy; drafts: {source}; context: 4096)')
            args += ['--server-log', str(log)]
        with patch.object(speed, 'HTTPConnection', Native), redirect_stdout(io.StringIO()):
            speed.main(args)
        self.requests = requests
        return json.loads(path.read_bytes())

    def test_stream_boundaries_and_hash(self):
        ids = [1, 23, 456, 0xffffffff]
        self.assertEqual(speed.token_sha(ids), '59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c')
        lines = stream(ids, 10)
        with patch.object(speed.time, 'perf_counter', side_effect=[2, 3, 6, 7, 8, 9]):
            r = speed.collect(lines, list(range(10)), 4, 1)
        self.assertEqual((r['ttft_s'], r['decode_s']), (1, 4))
        for bad in (lines[:-1], lines[1:], [b'data: {"error":"oops"}'],
                    [lines[0].replace(b'[1]', b'[2]'), *lines[1:]]):
            with self.assertRaises(ValueError):
                speed.collect(bad, list(range(10)), 4, 1)

    def test_cache_namespaces_and_rates(self):
        report = self.benchmark()
        salts = [r['cache_salt'] for r in self.requests]
        self.assertEqual(len(set(salts)), len(salts) - 1)
        self.assertEqual(salts[4], salts[5])
        self.assertTrue(all(r['temperature'] == 0 and r['ignore_eos'] and
                            r['stream_options']['tensorfold_token_stream_version'] == 1 for r in self.requests))
        rows = report['samples']
        self.assertEqual(rows['resume']['cached_tokens'], rows['prefix']['prompt_tokens'])
        self.assertEqual(report['summary']['median_prefill_tps'], rows['cold0']['prompt_tokens'] / 0.25)
        rows['cold0']['decode_s'] = rows['cold1']['decode_s'] = 2
        self.assertEqual(speed.summary(report)['median_decode_tps'], 3.5)
        rows['pair0'].update(first_s=1, decode_s=2)
        rows['pair1'].update(first_s=2, decode_s=3)
        self.assertEqual(speed.summary(report)['pair_decode_tps'], 14 / 4)
        rows['pair1']['first_s'] = 4
        self.assertIsNone(speed.summary(report)['pair_decode_tps'])

    def test_compare_all_modes_rechecks_evidence(self):
        plain, mtp = self.benchmark(), self.benchmark('mtp')
        self.assertTrue(speed.compare([plain, mtp, plain, mtp])['token_parity'])
        for key, field, value in [('cold1', 'cached_tokens', 1), ('resume', 'cached_tokens', 0),
                                  ('resume', 'token_sha256', 'a' * 64), ('pair1', 'token_sha256', 'b' * 64),
                                  ('cold0', 'drafted', None), ('cold0', 'drafted', 0),
                                  ('cold0', 'cached_tokens', False), ('prefix', 'token_sha256', None)]:
            bad = deepcopy(mtp)
            bad['samples'][key][field] = value
            with self.subTest(key=key, field=field, value=value), self.assertRaises(ValueError):
                speed.compare([plain, bad])
        bad = deepcopy(mtp)
        for key in ('cold0', 'cold1'):
            bad['samples'][key]['accepted'] = 0
        with self.assertRaisesRegex(ValueError, 'no verified draft work'):
            speed.compare([plain, bad])
        for key in ('cold0', 'cold1', 'resume'):
            mtp['samples'][key]['token_sha256'] = 'a' * 64
        (self.root / 'mtp').write_text(json.dumps(mtp))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            speed.main(['compare', str(self.root / 'plain'), str(self.root / 'mtp')])
        self.assertNotEqual(err.exception.code, 0)

    def test_copied_drafts_are_not_mtp(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.benchmark('mtp', source='copies only')


if __name__ == '__main__':
    unittest.main()
