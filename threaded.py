"""Keep single-worker light inference on a dedicated thread with its own CPU mask."""
import os
from concurrent.futures import ThreadPoolExecutor
from threading import get_native_id

from adaptive import BATCH, np, score_with
from gated import GatedInference


class ThreadedInference(GatedInference):
    """Sequential callers only, like GatedInference. Use as a context manager."""

    def __init__(self, policy, *, light_work=256, interval=3, reuse_ms=0):
        super().__init__(policy, light_work=light_work, interval=interval,
                         reuse_ms=reuse_ms, local_light=True)
        self.light_tid = None

    def __enter__(self):
        super().__enter__()
        try:
            self.light_pool = self.stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="light-inference"))
            self._single_light(0, np.arange(BATCH), 1)
        except BaseException:
            self.stack.close()
            raise
        return self

    def _on_thread(self, cpu, ids, steps):
        self.light_tid = get_native_id()
        if os.sched_getaffinity(0) != {cpu}:
            os.sched_setaffinity(0, {cpu})
        return score_with(self.local_predict, ids, steps)

    def _single_light(self, index, ids, steps):
        return self.light_pool.submit(self._on_thread, self.cpus[index], ids, steps).result(timeout=60)
