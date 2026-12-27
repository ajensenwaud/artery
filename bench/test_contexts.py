from types import SimpleNamespace
import unittest
from unittest.mock import patch

import context_results
import contexts
import protocol
import run


class ContextTest(unittest.TestCase):
    def test_sweep(self):
        plan = list(contexts.schedule(contexts.WINDOWS))
        self.assertEqual(len(plan), 72)
        self.assertEqual(len(set(plan)), 72)
        ids = [1] * max(contexts.WINDOWS)
        inputs = {name: (ids, [2, 3]) for name in contexts.ENDINGS}
        for i in range(0, len(plan), 2):
            context, workload, mode, label = plan[i]
            self.assertEqual(plan[i + 1][:3], (context, workload, mode))
            self.assertNotEqual(label, plan[i + 1][3])
            body = contexts.request(inputs, context, workload)
            self.assertEqual(len(body['prompt']) + body['max_tokens'], context)
            self.assertEqual(body['prompt'][-2:], [2, 3])
            self.assertTrue(body['ignore_eos'])

    def test_mtp_prose_and_code_only(self):
        windows = (32768, 65536, 131072)
        tasks = ('prose', 'code')
        plan = list(contexts.schedule(windows, tasks, ['mtp']))
        self.assertEqual(len(plan), 12)
        self.assertEqual(plan, [item for item in contexts.schedule(windows)
                                if item[1] in tasks and item[2] == 'mtp'])

    def test_servers(self):
        for ctx in contexts.WINDOWS:
            for mode in contexts.MODES:
                args = SimpleNamespace(context=ctx, no_prompt_cache=True, mtp_only=True, port=8000, model='snapshot')
                art, _ = run.launch('artery', mode, args)
                ref, env = run.launch('reference', mode, args)
                for cmd in (art, ref):
                    self.assertEqual(cmd[cmd.index('--context') + 1], str(ctx))
                self.assertEqual(art[-1], '--no-prompt-cache')
                self.assertEqual('mtp' in art, mode == 'mtp')
                self.assertEqual(ref[ref.index('--prompt-cache-gib') + 1], '0')
                self.assertEqual(ref[ref.index('--parallel') + 1], '1')
                self.assertNotIn('TF_LANE_TRACE', env)
                if mode == 'mtp':
                    self.assertEqual(ref[-2:], ['--mtp-drafts', '1'])
                    self.assertEqual(env['TF_X3_COPY_CAP'], '0')
                else:
                    self.assertIn('--no-drafts', ref)

    def test_token_array_requires_no_tokenizer_call(self):
        body = dict(model='qwen4', prompt=[8, 13], max_tokens=2)
        meta = dict(engine='qwen4', sampling='greedy', drafts=False, token_ids=[4, 6],
                    token_sha256=protocol.token_sha([4, 6]), enable_thinking=False, prefill_seconds=1, seconds=2)
        reply = dict(choices=[dict(text='test', finish_reason='length')], tensorfold=meta,
                     usage=dict(prompt_tokens=2, completion_tokens=2, total_tokens=4),
                     speculative=dict(drafted=0, accepted=0))
        with patch.object(protocol, 'post', return_value=(reply, 3)) as post:
            row = protocol.complete('local', 'reference', body, timeout=9000)
            post.assert_called_once_with('local', 'completions', body, timeout=9000)
            self.assertEqual(row['prompt_token_ids'], body['prompt'])

    def test_rates_do_not_hide_divergence(self):
        row = dict(label='reference', context=32768, workload='code', mode='mtp', prompt_tokens=32640,
                   completion_tokens=128, prompt_sha256='a', request_sha256='b', token_ids=[1, 2],
                   prefill_tps=150, decode_tps=50)
        row.update(accepted=39, drafted=51)
        samples = {'32768-code-mtp-reference': row}
        self.assertFalse(contexts.comparisons(samples))
        samples['32768-code-mtp-artery'] = dict(row, label='artery', token_ids=[1, 3])
        self.assertEqual(contexts.comparisons(samples)[0]['first_token_difference']['index'], 1)
        report = dict(config=dict(schema='artery-context-sweep-1', measurements=72), samples=samples, errors={})
        summary = list(context_results.results(report))
        self.assertIn('2/72 runs', summary[0])
        self.assertIn('39/51', summary[-1])
        self.assertIn('differ at 2', summary[-1])
        samples['32768-code-mtp-artery']['prompt_sha256'] = 'changed'
        with self.assertRaises(ValueError):
            contexts.comparisons(samples)
