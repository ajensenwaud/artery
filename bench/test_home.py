import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import contexts
import home
import protocol


class HomeTest(unittest.TestCase):
    def test_published_plans_and_samples(self):
        for argv, mode, count in [([], 'mtp', 16), (['--plain'], 'plain', 4)]:
            args = home.options(argv)
            r = json.loads((home.RESULTS / f'{mode}.json').read_text())
            cfg, rows = r['config'], r['samples']
            plan = list(contexts.schedule(args.windows, args.workloads, args.modes))
            self.assertEqual(len(plan), count)
            self.assertEqual(set(rows), {'-'.join(map(str, entry)) for entry in plan})
            self.assertEqual(contexts.comparisons(rows), r['pairs'])
            self.assertTrue(all(p['first_token_difference'] is None for p in r['pairs']))
            for c, w, m, label in plan:
                row = rows[f'{c}-{w}-{m}-{label}']
                self.assertEqual(row['prompt_sha256'], cfg['prompts'][f'{c}-{w}'])
                self.assertEqual(row['prompt_tokens'], c - 128)
                self.assertEqual(row['cached_tokens'], 0)
                self.assertEqual(len(row['token_ids']), 128)
                self.assertEqual(protocol.token_sha(row['token_ids']), row['token_sha256'])
                self.assertEqual(row['prefill_tps'], (c - 128) / row['prefill_s'])
                self.assertEqual(row['decode_tps'], 127 / row['decode_s'])
                self.assertEqual(row['drafted'] > 0, mode == 'mtp')
                self.assertLessEqual(row['accepted'], row['drafted'])
                other = rows[f'{c}-{w}-{m}-reference']
                self.assertEqual((row['accepted'], row['drafted']), (other['accepted'], other['drafted']))

    def test_subsets(self):
        args = home.options(['--smoke'])
        self.assertEqual((args.windows, args.workloads, args.modes), ([4096], ['prose'], ['mtp']))
        self.assertEqual(home.options(['--windows', '32', '128']).windows, [32768, 131072])

    def test_bad_download_is_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp, patch('home.subprocess.run') as curl:
            target = Path(tmp) / 'weights'
            part = Path(tmp) / 'weights.part'
            part.write_bytes(b'bad')
            digest = hashlib.sha256(b'abc').hexdigest()
            with self.assertRaisesRegex(ValueError, 'bad download'):
                home.download('https://example.org/file', target, digest, 3)
            self.assertFalse(part.exists() or target.exists())
            part.write_bytes(b'abc')
            home.download('https://example.org/file', target, digest, 3)
            self.assertEqual(target.read_bytes(), b'abc')
            curl.assert_not_called()

    def test_local_model_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, patch('home.download') as download:
            root = Path(tmp)
            path = root / 'file'
            path.write_bytes(b'abc')
            pin = dict(repo='example/model', revision='123', files={'file': [3, home.sha256(path)]})
            self.assertEqual(home.checkpoint(pin, root), root.resolve())
            path.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'incorrect checkpoint'):
                home.checkpoint(pin, root)
            self.assertEqual(path.read_bytes(), b'bad')
            download.assert_not_called()

    def test_sleep_and_input_drift(self):
        with tempfile.TemporaryDirectory() as tmp, patch('contexts.run.metadata', return_value={'reference_revision': 'rev'}), \
                patch('contexts.prepare', return_value=({'prose': ([1] * 3968, [])}, {})), \
                patch('contexts.sample', return_value={}) as sample, patch('contexts.time') as clock:
            args = home.options(['--smoke', '--output', tmp])
            expected = dict(metadata={'reference_revision': 'rev'}, prompts={'4096-prose': 'wrong'})
            with self.assertRaisesRegex(ValueError, 'prompt differs'):
                contexts.execute(args, expected)
            sample.assert_not_called()
            clock.time.side_effect = [0, 120, 120, 240]
            clock.monotonic.return_value = 0
            with self.assertRaisesRegex(ValueError, 'incomplete sweep'):
                contexts.execute(args)
            r = json.loads((Path(tmp) / 'report.json').read_text())
            self.assertFalse(r['samples'])
            self.assertEqual(len(r['errors']), 2)
            self.assertTrue(all('sleep' in msg for msg in r['errors'].values()))
