import unittest
from copy import deepcopy

if __package__:
    from . import matched
else:
    import matched


class MatchedTests(unittest.TestCase):
    def setUp(self):
        self.requests = dict(cold0=([17, 3], 4), prefix=([5], 1), resume=([5, 4], 3), replay=([5, 4], 3))
        self.trials = []
        for mode, variant, host in matched.schedule():
            samples = {}
            for key, (_, n) in self.requests.items():
                drafts = (n - 1) // 2 if mode == 'mtp' else 0
                timing = dict(cpu_ns=12, wall_ns=30, gpu_ns=15, submit_wait_ns=20, trace='f' * 16,
                              dispatches=10, commands=1, copies=4)
                samples[key] = dict(tokens=[7] * n, cached={'resume': 1, 'replay': 2}.get(key, 0),
                                    drafted=drafts, accepted=drafts, elapsed_ns=65, prefill=timing,
                                    decode=dict(timing, commands=n - 1, gpu_ns=15 if n > 1 else 0))
            self.trials.append(dict(mode=mode, variant=variant, host=host, samples=samples))

    def test_balanced_work_and_timing_units(self):
        matched.verify(self.trials, self.requests)
        summary = matched.summarise(self.trials, self.requests)
        for mode in matched.MODES:
            for variant in matched.VARIANTS:
                for host in matched.HOSTS:
                    metrics = summary[mode][variant][host]
                    self.assertEqual(metrics['samples'], 2)
                    self.assertEqual(metrics['decode_tps'], 1e8)
                    self.assertEqual(metrics['prefill_cpu_us_per_token'], 0.006)
                    self.assertEqual(metrics['decode_gpu_us_per_token'], 0.005)

    def test_packet_and_order(self):
        self.assertEqual(matched.wire({'one': ([123], 2)}), bytes([1, 0, 0, 0, 2, 0, 0, 0, 123, 0, 0, 0]))
        for mode in matched.MODES:
            order = [(v, h) for m, v, h in matched.schedule() if m == mode]
            self.assertEqual(order, order[::-1])
            self.assertEqual(set(order[:4]), {(v, h) for v in matched.VARIANTS for h in matched.HOSTS})

    def test_fail_closed_on_drift(self):
        for field, value in [('trace', 'c' * 16), ('dispatches', 9), ('copies', 5), ('gpu_ns', 0), ('cpu_ns', 0),
                             ('commands', 2), ('submit_wait_ns', 1000)]:
            trials = deepcopy(self.trials)
            trials[1]['samples']['cold0']['decode'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                matched.verify(trials, self.requests)
        for field, value in [('tokens', [13, 7, 7]), ('accepted', 0), ('cached', 0)]:
            trials = deepcopy(self.trials)
            trials[-1]['samples']['resume'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                matched.verify(trials, self.requests)
        with self.assertRaises(ValueError):
            matched.verify(self.trials[:-1], self.requests)
