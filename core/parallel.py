"""
Shared pool of worker processes for the CPU-heavy model computations
=====================================================================

The Cosserat model is solved in Python + numba and holds the GIL between numba
calls, so threads do not run it in parallel: separate processes do.

One pool is created on first use and kept for the rest of the session (starting
the processes costs a few seconds). Tasks receive the model as an argument, so a
change of tubes / loads needs no new pool.

This module only imports the standard library, so worker processes start quickly.
Inside a worker process `get_pool()` returns None and callers run serially
(no nested pools).
"""
from __future__ import annotations

import atexit
import multiprocessing
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

_LOCK = threading.Lock()
_POOL: ProcessPoolExecutor | None = None
_POOL_N = 0
_WANTED = 0          # 0 = auto


def default_workers() -> int:
    """All logical cores but one (left for the GUI)."""
    return max(1, (os.cpu_count() or 2) - 1)


def set_workers(n: int | None):
    """Number of worker processes (0 / None = auto). Takes effect at the next get_pool()."""
    global _WANTED
    _WANTED = max(0, int(n or 0))


def workers() -> int:
    return _WANTED or default_workers()


def in_worker() -> bool:
    return multiprocessing.parent_process() is not None


def _init_worker():
    # one thread per process: the pool already uses every core
    os.environ.update({k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                        "MKL_NUM_THREADS")})


def get_pool() -> ProcessPoolExecutor | None:
    """The shared pool, or None when parallel execution is off (1 worker) or when
    called inside a worker process."""
    global _POOL, _POOL_N
    if in_worker():
        return None
    n = workers()
    if n <= 1:
        return None
    with _LOCK:
        if _POOL is not None and _POOL_N != n:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None
        if _POOL is None:
            # BLAS libraries read these when they load, i.e. at the children's start
            keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            old = {k: os.environ.get(k) for k in keys}
            os.environ.update({k: "1" for k in keys})
            try:
                _POOL = ProcessPoolExecutor(max_workers=n, initializer=_init_worker)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            _POOL_N = n
        return _POOL


def warm_up():
    """Start the worker processes in the background (e.g. when the GUI opens)."""
    pool = get_pool()
    if pool is not None:
        for _ in range(_POOL_N):
            pool.submit(_noop)


def _noop():
    from core import ctr_model  # noqa: F401  (loads numpy / scipy / numba-cached code)


def shutdown():
    global _POOL
    with _LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


atexit.register(shutdown)


def run_tasks(fn, tasks, on_result=None, stop=None, serial_stop_check=True):
    """Run fn(*args) for every args tuple in `tasks`, in parallel when possible.

    on_result(i, result) is called (in the calling thread) as results arrive.
    stop() -> True cancels the tasks not yet started and returns early.
    Returns a list with the results in task order (None where not computed)."""
    tasks = list(tasks)
    out = [None] * len(tasks)
    pool = get_pool() if len(tasks) > 1 else None

    def got(i, r):
        out[i] = r
        if on_result is not None:
            on_result(i, r)

    if pool is None:
        for i, a in enumerate(tasks):
            got(i, fn(*a))
            if serial_stop_check and stop is not None and stop():
                break
        return out
    futs = {pool.submit(fn, *a): i for i, a in enumerate(tasks)}
    try:
        while futs:
            fin, _ = wait(futs, timeout=0.3, return_when=FIRST_COMPLETED)
            for f in fin:
                got(futs.pop(f), f.result())
            if stop is not None and stop():
                break
    finally:
        for f in futs:          # Stop or error: drop what has not started
            f.cancel()
    return out
