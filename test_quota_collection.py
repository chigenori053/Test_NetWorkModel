import os
import unittest
from unittest.mock import patch

from adaptive import Policy, np
from chunk_feedback import ChunkFeedback
from workshare import WorkSharingInference


class QuotaCollectionTests(unittest.TestCase):
    def test_conflicting_options(self):
        with self.assertRaises(ValueError):
            ChunkFeedback(use_quota=True, collect_quota=False)

    def test_counter_reads_and_inference(self):
        cpus = tuple(sorted(os.sched_getaffinity(0))[:2])
        if len(cpus) < 2:
            self.skipTest("Needs two CPUs")
        policy = Policy(cpus, [(2048, 1, n, 1/n) for n in (1, 2)])
        ids = np.arange(2047)[::-1]
        for collect in (True, False):
            with self.subTest(collect=collect):
                control = ChunkFeedback(use_quota=False, collect_quota=collect)
                with WorkSharingInference(policy, feedback_chunks=control) as engine:
                    ref, _ = engine.run(ids, workers=1)
                    with patch("workshare.throttle_count", side_effect=range(6)) as counter:
                        for selected in ("three", "fixed", "five"):
                            scores, _ = engine.run(ids)
                            np.testing.assert_allclose(scores, ref, atol=1e-6, rtol=1e-5)
                            self.assertEqual(scores.argmax(), ref.argmax())
                            self.assertEqual(engine.chunk_report["selected"], selected)
                            self.assertEqual(engine.chunk_report["limited"], 1 if collect else None)
                            self.assertIsNone(control.history[len(ids), 1][-1][3])
                        engine.run(ids[:128])
                        self.assertFalse(engine.chunk_report)
                        self.assertEqual(counter.call_count, 6 if collect else 0)
