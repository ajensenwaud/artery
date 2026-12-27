import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import quality
else:
    import quality


MMLU = [
    {'question_id': i + 10, 'category': subject, 'question': f'{i} plus one?',
     'options': [str(i), str(i + 1)], 'answer': 'B'}
    for i, subject in enumerate(['math', 'physics', 'math', 'history'])
]
GSM = [{'question': 'A ' * n + 'question?', 'answer': 'Hidden work.\n#### 1,200'} for n in range(8)]


def reply(text, finish='stop', thinking=False):
    return io.BytesIO(json.dumps({
        'choices': [{'message': {'content': text}, 'finish_reason': finish}],
        'usage': {'prompt_tokens': 20, 'completion_tokens': 1},
        'tensorfold': {'enable_thinking': thinking, 'token_ids': [ord(text[0])]},
    }).encode())


class QualityTests(unittest.TestCase):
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

    @patch.object(quality, 'urlopen')
    def test_reject_truncation_and_thinking(self, send):
        send.side_effect = [reply('B', 'length'), reply('B', thinking=True)]
        item = (10, 'math', MMLU[0])
        result = quality.evaluate('http://localhost', {}, item)
        self.assertFalse(result['correct'])
        self.assertIsNone(result['prediction'])
        with self.assertRaisesRegex(ValueError, 'thinking'):
            quality.evaluate('http://localhost', {}, item)

    @patch.object(quality, 'load', side_effect={'mmlu-pro': MMLU, 'gsm8k': GSM}.__getitem__)
    @patch.object(quality, 'urlopen')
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
        requests = [call.args[0] for call in send.call_args_list]
        self.assertEqual(requests[0].full_url, 'http://127.0.0.1:8010/v1/chat/completions')
        self.assertEqual(requests[0].data, requests[2].data)
        self.assertEqual(requests[1].data, requests[3].data)
        self.assertNotIn(b'Hidden work', requests[1].data)
        payload = json.loads(requests[0].data)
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
