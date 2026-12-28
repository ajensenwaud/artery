import json
import unittest
from unittest.mock import patch

import control


class MetalControlTest(unittest.TestCase):
    def test_mtp_only_through_128k(self):
        samples = json.loads((control.home.RESULTS / 'mtp.json').read_text())['samples']
        plan = list(control.plan())
        self.assertEqual(len(plan), 6)
        self.assertEqual({(c, w, m) for c, w, m, _ in plan}, {
            (c, w, 'mtp') for c in (32768, 65536, 131072) for w in ('code', 'prose')})
        self.assertEqual(sum(hosts[0] == 'blood' for *_, hosts in plan), 3)
        for c, w, m, hosts in plan:
            self.assertEqual(set(hosts), {'blood', 'zig'})
            self.assertIn(f'{c}-{w}-{m}-reference', samples)

    def test_receipt_must_cover_all_dispatches(self):
        line = ('control host=blood targets=8 drafts=3 rows=23 grids=9400 copies=89 '
                'barriers=500 commits=31 unknown=0 trace=0123456789abcdef')
        self.assertEqual(control.receipts(line, 'blood', 1)[0]['grids'], 9400)
        for wrong in ('', line.replace('unknown=0', 'unknown=1'), line.replace('blood', 'zig'),
                      line.replace('grids=9400', 'grids=0'), line + '\n' + line):
            with self.assertRaises(ValueError):
                control.receipts(wrong, 'blood', 1)

    def test_equal_outputs_alone_are_not_enough(self):
        samples = json.loads((control.home.RESULTS / 'mtp.json').read_text())['samples']
        zig = dict(samples['32768-prose-mtp-reference'], metal={'trace': 'a'})
        blood = dict(zig, prefill_s=5, decode_s=1)
        control.equal(zig, blood)
        for changed in [dict(metal={'trace': 'b'}), dict(cached_tokens=1), dict(accepted=0),
                        dict(request_sha256='other'), dict(token_ids=[])]:
            with self.assertRaises(ValueError):
                control.equal(zig, dict(blood, **changed))

    def test_no_unattended_battery_timings(self):
        with patch('control.on_ac', return_value=False):
            with self.assertRaisesRegex(ValueError, 'Plug in'):
                control.require_power(False)
