import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import parity
import run


class ParityTest(unittest.TestCase):
    def test_profile(self):
        args = SimpleNamespace(port=18427, model='snapshot', row_trace='test.jsonl', no_prompt_cache=True)
        cmd, env = run.launch('reference', 'mtp', args)
        for flag, value in [('--parallel', '1'), ('--mtp-drafts', '1'), ('--prompt-cache-gib', '0')]:
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertEqual(env['TF_X3_COPY_CAP'], '0')
        self.assertEqual(env['TF_LANE_TRACE'], 'test.jsonl')
        cmd, _ = run.launch('bloodflow', 'mtp', args)
        self.assertEqual(cmd[-3:], ['mtp', '--no-prompt-cache', '--trace-rows'])
        args.no_prompt_cache = False
        args.reply_cache = True
        cmd, _ = run.launch('bloodflow', 'plain', args)
        self.assertEqual(cmd[-2:], ['--reply-cache', '--trace-rows'])
        cmd, _ = run.launch('reference', 'plain', args)
        self.assertEqual(cmd[cmd.index('--prompt-cache-gib') + 1], '2')
        self.assertNotIn('--reply-cache', cmd)
        args.reply_cache = False
        cmd, _ = run.launch('bloodflow', 'plain', args)
        self.assertNotIn('--reply-cache', cmd)

    def test_startup(self):
        log = Mock()
        args = SimpleNamespace(base='http://127.0.0.1:18427', no_prompt_cache=True)
        log.read_text.return_value = (
            'ready: model qwen4 (mlx) | context 8192 (--context), 1 lane | lossless: mtp drafts, copy drafts\n'
            'prompt chunks of up to 16 tokens\n'
            'serving qwen4 at http://127.0.0.1:18427/v1 (sampling: greedy; drafts: MTP + copies; context: 8192)')
        self.assertEqual(parity.startup(log, 'reference', 'mtp', args), 'MTP + copies')
        args.no_prompt_cache = False
        with self.assertRaises(ValueError):
            parity.startup(log, 'reference', 'mtp', args)

    def test_reply_cache_startup(self):
        args = SimpleNamespace(base='http://127.0.0.1:18427', no_prompt_cache=False, reply_cache=True)
        log = Mock()
        flags = f'serving qwen4 at {args.base}/v1; context: 8192; mtp: true; prompt rows: 16; cache: true'
        log.read_text.return_value = flags + '; reply cache: false'
        with self.assertRaises(ValueError):
            parity.startup(log, 'bloodflow', 'mtp', args)
        log.read_text.return_value = flags + '; reply cache: true'
        self.assertEqual(parity.startup(log, 'bloodflow', 'mtp', args), 'MTP')

    def test_rows(self):
        def event(kind, a, b):
            return json.dumps(dict(kind=kind, rows_from=a, rows_to=b, id=17, ok=True))
        lines = [event('submit', 0, 19), event('fill', 2, 18), event('decode', 0, 1),
                 event('fill', 18, 19), event('decode', 1, 3)]
        row = dict(prompt_tokens=19, completion_tokens=3, cached_tokens=2)
        other = row.copy()
        parity.trace('reference', lines, [row])
        parity.trace('bloodflow', ['rows: [[16,1],[1,2]]'], [other])
        self.assertEqual(row, other)
        lines[1] = event('fill', 0, 18)
        parity.trace('reference', lines, [row])
        self.assertEqual(row, other)
        for broken in (lines[:-1], lines[:1] + lines[2:], lines + [lines[0]]):
            with self.assertRaises(ValueError):
                parity.trace('reference', broken, [row])
        with self.assertRaises(ValueError):
            parity.trace('bloodflow', ['rows: [[16],[1,2]]'], [other])

    def test_differences(self):
        a = dict(request_sha256='x', prompt_sha256='y', prompt_tokens=2, prompt_token_ids=[0, 1],
                 fill=[2], decode=[1, 2], cached_tokens=0, drafted=1, accepted=1, token_ids=[1, 2, 3])
        with self.assertRaises(ValueError):
            parity.compare(a, dict(a, prompt_token_ids=[0, 2]))
        self.assertEqual(parity.compare(a, a)['differences'], [])
        other = parity.compare(a, dict(a, fill=[1, 1], decode=[1, 1, 1]))
        self.assertEqual(other['differences'], ['fill', 'decode'])
        self.assertIsNone(other['first_token_difference'])
        self.assertEqual(parity.difference([1, 2], [1, 4]), dict(index=1, reference=2, bloodflow=4))
        self.assertEqual(parity.difference([1], [1, 2]), dict(index=1, reference=None, bloodflow=2))
