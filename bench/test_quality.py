import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import audit, quality, run
else:
    import audit
    import quality
    import run


MMLU = [
    {'question_id': i + 10, 'category': subject, 'question': f'{i} plus one?',
     'options': [str(i), str(i + 1)], 'answer': 'B'}
    for i, subject in enumerate(['math', 'physics', 'math', 'history'])
]
GSM = [{'question': 'A ' * n + 'question?', 'answer': 'Hidden work.\n#### 1,200'} for n in range(8)]


def reply(text, finish='stop', thinking=False, n=1):
    return {
        'choices': [{'message': {'content': text}, 'finish_reason': finish}],
        'usage': {'prompt_tokens': 20, 'completion_tokens': n, 'total_tokens': 20 + n},
        'bloodflow': {'engine': 'bloodflow', 'sampling': 'greedy', 'enable_thinking': thinking,
                      'token_ids': [ord(text[0])] * n if n else [], 'prompt_token_ids': [123] * 20,
                      'mtp': False, 'drafts': 0, 'accepted': 0, 'prefill_ns': 100, 'decode_ns': 100},
    }, 0.1


class QualityTests(unittest.TestCase):
    @unittest.skipUnless(all((quality.DATA / f'{name}.jsonl').exists() for name in quality.SOURCES),
                         'pinned test data not prepared')
    def test_pinned_gold_answer_coverage(self):
        for name, expected in [('mmlu-pro', 12032), ('gsm8k', 1319)]:
            size, items = quality.selected(name, 42, None)
            self.assertEqual(size, expected)
            for item in items:
                answer = quality.score(item, {'finish_reason': 'stop', 'response': ''})
                self.assertIsNotNone(answer['expected'])

    @patch.object(quality.protocol, 'post')
    def test_eos_only_and_single_token_zero_decode(self, send):
        for text, n in [('', 0), ('B', 1)]:
            bf, elapsed = reply(text, n=n)
            bf['bloodflow']['decode_ns'] = 0
            ids = bf['bloodflow']['token_ids']
            ref = deepcopy(bf)
            del ref['bloodflow']
            ref['tensorfold'] = dict(engine='native', token_ids=ids, token_sha256=quality.protocol.token_sha(ids),
                                     drafts=False, sampling='greedy', enable_thinking=False,
                                     prefill_seconds=0.5, seconds=0)
            ref['speculative'] = dict(drafted=0, accepted=0)
            send.side_effect = [({'tokens': [321] * 20, 'count': 20}, 0), (ref, elapsed), (bf, elapsed)]
            for label in ('reference', 'bloodflow'):
                result = quality.evaluate('http://localhost', quality.settings('test', 42),
                                          (10, 'math', MMLU[0]), label)
                self.assertEqual(result['correct'], n == 1)
                self.assertEqual(result['token_ids'], ids)
            tokenize, reference, standalone = send.call_args_list[-3:]
            self.assertEqual(tokenize.args[1], 'tokenize')
            self.assertEqual(tokenize.args[2], reference.args[2])
            self.assertEqual(reference.args[2], standalone.args[2])

    def test_corrupt_cache_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(quality, 'DATA', Path(directory)):
            for name in quality.SOURCES:
                (quality.DATA / f'{name}.jsonl').write_bytes(b'{}\n')
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    quality.load(name)

    def test_stratified_prefix_and_full_coverage(self):
        for name, rows, count in [('mmlu-pro', MMLU, 3), ('gsm8k', GSM, 4)]:
            full = quality.select(name, rows, 42, None)
            sample = quality.select(name, rows, 42, count)
            self.assertEqual(sample, full[:count])
            self.assertEqual(len({group for _, group, _ in sample}), count)
            self.assertEqual(len(full), len(rows))
            self.assertEqual(len({qid for qid, _, _ in full}), len(rows))
            self.assertNotEqual(full, quality.select(name, rows, 7, None))

    def test_strict_answer_forms(self):
        self.assertEqual(quality.parse(MMLU[0], ' B\n'), 'B')
        for invalid in ('b', 'C', 'B.', 'A or B', 'Answer: B', ''):
            self.assertIsNone(quality.parse(MMLU[0], invalid))
        self.assertEqual(quality.parse(GSM[0], ' -1,200 '), '-1200')
        for invalid in ('1,20', '1200.0', '1200 dollars', '#### 1200', '5\n1200', ''):
            self.assertIsNone(quality.parse(GSM[0], invalid))

    def test_only_final_answer_is_scored(self):
        self.assertEqual(quality.final_answer(MMLU[0], 'A is wrong.\nAnswer: **B**'), 'B')
        self.assertEqual(quality.final_answer(GSM[0], '2 * 600\nAnswer: 1,200'), '1200')
        for text in ('Answer: A\nMaybe B', 'Answer: A or B', 'A\nB', ''):
            self.assertIsNone(quality.final_answer(MMLU[0], text))

    @patch.object(quality.protocol, 'post')
    def test_reject_truncation_and_thinking(self, send):
        send.side_effect = [reply('B', 'length', n=512), reply('B', thinking=True), reply('B', 'length')]
        args = ('http://localhost', quality.settings('test', 42), (10, 'math', MMLU[0]), 'bloodflow')
        result = quality.evaluate(*args)
        self.assertFalse(result['correct'])
        self.assertIsNone(result['prediction'])
        with self.assertRaisesRegex(ValueError, 'thinking'):
            quality.evaluate(*args)
        with self.assertRaisesRegex(ValueError, 'inconsistent completion'):
            quality.evaluate(*args)

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality.protocol, 'post')
    def test_resumable_full_splits_and_receipt_validation(self, send, load):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def evaluate(binary='abc', resume=True):
                return quality.run('http://localhost', 'test', 42, None, receipts=root,
                                   identity={'binary': binary}, resume=resume)

            send.side_effect = [reply('B'), reply('B'), TimeoutError()]
            with self.assertRaises(TimeoutError):
                evaluate(resume=False)
            self.assertEqual(len(list(root.glob('*/mmlu-pro/*.json'))), 2)
            send.reset_mock()
            send.side_effect = [reply('B') for _ in range(2)] + [reply('1200') for _ in GSM]
            report = evaluate()
            self.assertEqual(send.call_count, len(MMLU) + len(GSM) - 2)
            quality.validate(report)
            for dataset in report['datasets'].values():
                self.assertEqual(dataset['scope'], 'full')
                self.assertEqual(dataset['correct'], dataset['population'])
            with self.assertRaisesRegex(ValueError, 'different checkpoint'):
                evaluate('different')
            path = next(root.glob('*/mmlu-pro/*.json'))
            stale = json.loads(path.read_bytes())
            stale['result']['token_ids'] = []
            path.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, 'corrupt receipt'):
                evaluate()
            # Starting over never silently picks up the old session.
            send.side_effect = [TimeoutError()]
            with self.assertRaises(TimeoutError):
                evaluate(resume=False)

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality, 'evaluate')
    def test_alternating_turns_keep_per_dataset_order(self, evaluate, load):
        evaluate.side_effect = lambda url, config, item, label: dict(id=item[0], prediction='A', correct=False)
        turns = quality.rounds('http://localhost', 'test', 42, None, 'bloodflow', batch=2)
        self.assertIsNone(next(turns))
        self.assertEqual(evaluate.call_count, 2)
        self.assertIn('options', evaluate.call_args_list[0].args[2][2])
        self.assertNotIn('options', evaluate.call_args_list[1].args[2][2])
        *pauses, report = turns
        self.assertTrue(all(step is None for step in pauses))
        for name, dataset in report['datasets'].items():
            _, expected = quality.selected(name, 42, None)
            self.assertEqual([x['id'] for x in dataset['items']], [q[0] for q in expected])

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality.protocol, 'post')
    def test_publish_requires_two_complete_receipt_sets(self, send, load):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            save = quality.protocol.save
            meta = dict(checkpoint='snapshot', model='qwen4', bloodflow_revision='a', reference_revision='b',
                        binary_sha256={'reference': 'x', 'bloodflow': 'y'}, bloodflow_metallib_sha256='gpu',
                        checkpoint_manifest_sha256='model', reference_env={})
            save(root / 'paired.json', meta)
            reports = {}
            for label in ('bloodflow', 'reference'):
                identity = dict(binary=meta['binary_sha256'][label], manifest='model', metallib='gpu', environment={})
                send.side_effect = [reply('B') for _ in MMLU] + [reply('1200') for _ in GSM]
                # Reuse the fake response generator. Label the simulated reference rows separately.
                complete = quality.protocol.complete
                def fake(url, engine, body):
                    return dict(complete(url, 'bloodflow', body), label=engine, engine=engine)
                with patch.object(quality.protocol, 'complete', side_effect=fake):
                    reports[label] = quality.run('http://localhost', 'qwen4', 42, None, label,
                                                 receipts=root / 'receipts' / label, identity=identity)
            comparison = quality.compare(reports['reference'], reports['bloodflow'])
            save(root / 'summary.json', dict(meta, quality_comparison=comparison))
            audit.audit(root, root, True)
            output = root / 'quality.json'
            self.assertEqual(audit.load(output)['reference']['gsm8k']['correct'], len(GSM))
            output.unlink()
            next(root.glob('receipts/reference/*/gsm8k/*.json')).unlink()
            audit.audit(root, root, False)
            with self.assertRaisesRegex(ValueError, 'incomplete reference gsm8k'):
                audit.audit(root, root, True)
            self.assertFalse(output.exists())

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality.protocol, 'post')
    def test_standalone_full_resume_binds_metallib(self, send, load):
        send.side_effect = [reply('B') for _ in MMLU] + [reply('1200') for _ in GSM]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'snapshot'
            model.mkdir()
            (model / 'config.json').write_text('{}')
            (root / 'bloodflow').write_bytes(b'engine')
            library = root / 'bloodflow.metallib'
            library.write_bytes(b'v1')
            argv = ['run.py', '--model', str(model), '--standalone-only', '--quality-only', '--full', '--resume']
            with patch.object(run, 'RUNS', root), patch.object(run, 'serve', return_value=nullcontext()), \
                    patch.object(run, 'BINARIES', {'bloodflow': root / 'bloodflow'}), patch('sys.argv', argv), \
                    redirect_stdout(io.StringIO()):
                run.main()
                run.main()
                self.assertEqual(send.call_count, len(MMLU) + len(GSM))
                path = root / 'full' / 'summary.json'
                summary = json.loads(path.read_bytes())
                self.assertEqual(summary['quality']['bloodflow']['gsm8k']['correct'], len(GSM))
                library.write_bytes(b'v2')
                with self.assertRaisesRegex(ValueError, 'different checkpoint'):
                    run.main()
                self.assertFalse(path.exists())

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality.protocol, 'post')
    def test_missing_duplicate_and_forged_answers_fail_closed(self, send, load):
        send.side_effect = [reply('B'), reply('B'), reply('1200'), reply('1200')]
        report = quality.run('http://localhost', 'test', 42, 2)
        for change in ('missing', 'duplicate', 'score', 'empty', 'count', 'ids'):
            bad = deepcopy(report)
            dataset = bad['datasets']['mmlu-pro']
            items = dataset['items']
            if change == 'missing':
                items.pop()
            elif change == 'duplicate':
                items[0] = items[1]
            elif change == 'score':
                dataset['correct'] = 0
            elif change == 'empty':
                items[0]['response'] = ''
            elif change == 'count':
                items[0]['completion_tokens'] = 2
            else:
                items[0]['token_ids'] = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                quality.compare(bad, bad)

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality.protocol, 'post')
    def test_cli_compares_identical_requests(self, send, load):
        def cli(*args):
            with patch('sys.argv', ['quality.py', *args]), redirect_stdout(io.StringIO()) as out:
                quality.main()
            return out.getvalue()

        send.side_effect = [reply(text) for text in ['B', '1200', 'A', '1200']]
        with tempfile.TemporaryDirectory() as directory:
            files = [str(Path(directory) / f'{port}.json') for port in (8010, 8011)]
            for port, file in zip((8010, 8011), files):
                summary = cli('--url', f'http://127.0.0.1:{port}', '--model', 'test',
                              '--limit', '1', '--output', file)
                self.assertIn('gsm8k subset: 1/1', summary)
            delta = json.loads(cli('--compare', *files))
            left, right = [json.loads(Path(file).read_text()) for file in files]
        requests = [call.args[2] for call in send.call_args_list]
        self.assertEqual(send.call_args_list[0].args[:2], ('http://127.0.0.1:8010', 'chat/completions'))
        self.assertEqual(requests[0], requests[2])
        self.assertEqual(requests[1], requests[3])
        self.assertNotIn('Hidden work', json.dumps(requests[1]))
        payload = requests[0]
        self.assertEqual(payload['temperature'], 0)
        self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])
        self.assertIn('B. ', payload['messages'][0]['content'])
        item = left['datasets']['mmlu-pro']['items'][0]
        self.assertEqual(item['token_ids'], [ord('B')])
        self.assertEqual(item['prompt_tokens'], 20)
        self.assertGreaterEqual(item['seconds'], 0)
        self.assertEqual(delta['mmlu-pro']['changed_predictions'], [item['id']])
        self.assertEqual(delta['mmlu-pro']['accuracy_delta'], -1)
        self.assertEqual(delta['gsm8k']['changed_tokens'], [])
        item['request_sha256'] = 'changed prompt'
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            quality.compare(left, right)


if __name__ == '__main__':
    unittest.main()
