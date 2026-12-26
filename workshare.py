"""Dynamically distribute batches across the same pinned inference processes."""
from concurrent.futures import wait
from time import perf_counter_ns, process_time_ns

import adaptive
from adaptive import BATCH, mp, np
from chunk_feedback import ChunkFeedback, throttle_count
from threaded import ThreadedInference


def consume(first, size, steps):
    start = perf_counter_ns()
    cpu = process_time_ns()
    inputs, outputs, cursor = adaptive.shared_state
    ids = np.frombuffer(inputs, dtype=np.int64, count=size)
    scores = np.frombuffer(outputs, dtype=np.float32, count=size)
    offset = first
    count = 0
    while offset < size:
        end = min(size, offset+BATCH)
        scores[offset:end] = adaptive.score(ids[offset:end], steps)
        count += end-offset
        with cursor.get_lock():
            offset = cursor.value
            cursor.value += BATCH
    return count, process_time_ns()-cpu, start, perf_counter_ns()


def claim_size(remaining, workers, pressure, min_chunk=32):
    """Guided scheduling: leave several claims per worker, shrink near the tail."""
    if remaining <= 0:
        return 0
    if workers < 1:
        raise ValueError("Expected at least one worker")
    if remaining <= workers * BATCH:
        limit = BATCH // (4 if pressure else 2)
    elif pressure:
        limit = BATCH
    elif remaining >= workers * 8 * BATCH:
        limit = 4 * BATCH
    elif remaining >= workers * 4 * BATCH:
        limit = 2 * BATCH
    else:
        limit = BATCH
    # Only the last, incomplete claim may contain fewer than min_chunk rows.
    return min(remaining, max(min_chunk, limit))


def consume_guided(first, size, steps, workers, pressure, min_chunk=32):
    start = perf_counter_ns()
    cpu = process_time_ns()
    inputs, outputs, cursor = adaptive.shared_state
    ids = np.frombuffer(inputs, dtype=np.int64, count=size)
    scores = np.frombuffer(outputs, dtype=np.float32, count=size)
    offset, width = first, BATCH
    count = 0
    claims = []
    while width:
        wall_start = perf_counter_ns()
        cpu_start = process_time_ns()
        end = offset + width
        scores[offset:end] = adaptive.score(ids[offset:end], steps)
        used = process_time_ns() - cpu_start
        wall = perf_counter_ns() - wall_start
        count += width
        claims.append((width, pressure))
        # CPU time / elapsed time approximates the share of time actually running.
        pressure = .6 * pressure + .4 * max(0., 1 - used / max(1, wall))
        with cursor.get_lock():
            offset = cursor.value
            width = claim_size(size-offset, workers, pressure >= .20, min_chunk)
            cursor.value = offset + width
    return count, process_time_ns()-cpu, start, perf_counter_ns(), claims


def use_three_levels(nodes, steps):
    """Single-step frontiers up to the calibrated size, with room for a 256 claim."""
    # Two workers need two initial batches plus eight unclaimed batches.
    return steps == 1 and 10 * BATCH <= nodes <= 2048


class WorkSharingInference(ThreadedInference):
    """Single outstanding request. Results are copied before the next call."""

    def __init__(self, policy, *, max_nodes=65536, adaptive_chunks=False, min_chunk=32,
                 auto_chunks=False, feedback_chunks=False, **kwargs):
        super().__init__(policy, **kwargs)
        if max_nodes < 1:
            raise ValueError("max_nodes must be positive")
        if type(min_chunk) is not int or min_chunk not in (32, 128):
            raise ValueError("min_chunk must be 32 or 128")
        if sum(map(bool, (auto_chunks, adaptive_chunks, feedback_chunks))) > 1:
            raise ValueError("Choose only one chunk scheduling mode")
        if isinstance(feedback_chunks, ChunkFeedback):
            self.chunk_controller = feedback_chunks
        else:
            self.chunk_controller = ChunkFeedback() if feedback_chunks else None
        self.chunk_report = {}
        self.auto_chunks = auto_chunks
        self.min_chunk = BATCH if auto_chunks else min_chunk
        ctx = mp.get_context("spawn")
        self.worker_state = (ctx.RawArray("q", max_nodes), ctx.RawArray("f", max_nodes),
                             ctx.Value("q", 0))
        self.max_nodes = max_nodes
        self.pending = []
        self.adaptive_chunks = adaptive_chunks
        self.claims = ()

    def run(self, ids, steps=1, workers=None):
        if self.chunk_controller is not None:
            self.chunk_report = {}
            self.claims = ()
        return super().run(ids, steps, workers)

    def _evaluate(self, ids, steps, cpus):
        self.claims = ()
        n = len(ids)
        if (n > self.max_nodes or n < len(cpus)*BATCH or len(cpus) < 2
                or not np.can_cast(ids.dtype, np.int64, casting="safe")):
            return super()._evaluate(ids, steps, cpus)
        guided = use_three_levels(n, steps) if self.auto_chunks else self.adaptive_chunks
        if self.pending:
            # Do not overwrite the buffers after a partially submitted or failed request.
            if wait(self.pending, timeout=60).not_done:
                raise TimeoutError("Previous inference is still using shared buffers")
            self.pending.clear()
        minimum = self.min_chunk
        if self.chunk_controller is not None:
            key = (n, steps)
            initial = "three" if use_three_levels(n, steps) else "fixed"
            selected, decision = self.chunk_controller.choose(key, initial)
            guided = selected != "fixed"
            minimum = BATCH if selected == "three" else 32
            collect = self.chunk_controller.collect_quota
            before = throttle_count() if collect else None
            begin = perf_counter_ns()
        inputs, outputs, cursor = self.worker_state
        np.frombuffer(inputs, dtype=np.int64, count=n)[:] = ids
        # Guarantee each worker a first batch. Claim subsequent work on completion.
        cursor.value = len(cpus)*BATCH
        for i, cpu in enumerate(cpus):
            pool = self.pools[self.cpus.index(cpu)]
            if guided:
                self.pending.append(pool.submit(consume_guided, i*BATCH, n, steps, len(cpus),
                                                self.balance.pressure[cpu], minimum))
            else:
                self.pending.append(pool.submit(consume, i*BATCH, n, steps))
        results = [job.result(timeout=60) for job in self.pending]
        if guided:
            counts, times, starts, ends, self.claims = zip(*results)
        else:
            counts, times, starts, ends = zip(*results)
        self.pending.clear()
        if sum(counts) != n:
            raise RuntimeError("Incomplete batch allocation")
        self.worker_times = starts, ends
        result = np.frombuffer(outputs, dtype=np.float32, count=n).copy()
        if self.chunk_controller is not None:
            ms = (perf_counter_ns() - begin) / 1e6
            after = throttle_count() if collect else None
            limited = None if before is None or after is None or after < before else after > before
            gap = (max(ends) - min(ends)) / 1e6
            self.chunk_controller.observe(key, selected, ms, gap, limited)
            self.chunk_report = dict(selected=selected, decision=decision, dispatch_ms=ms,
                                     limited=None if limited is None else int(limited))
        # Worker-count feedback uses only the number of rows handled by each process.
        return result, [range(k) for k in counts], times, [b-a for a, b in zip(starts, ends)]

    def _sleep(self, ids, steps):
        count = self.policy.choose(len(ids), steps)
        result, parts, _, _ = self._evaluate(ids, steps, self.cpus[:count])
        self.sleep_counts = tuple(map(len, parts))
        return result, count
