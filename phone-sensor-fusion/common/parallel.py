"""Running independent pieces of work (one per recording) in worker processes."""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

# Environment variables that cap the threads of numpy's BLAS, OpenMP, and Polars: set for the
# workers, before they import them, so that N workers use N cores (and N allocator arenas) and
# not N times as many.
_ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS")


def default_jobs() -> int:
    return os.cpu_count() or 1


@contextmanager
def pool(jobs: int, initializer=None, initargs=()):
    """A process pool of `jobs` workers, each held to one numpy thread.

    Workers are spawned, not forked, on every platform: fork isn't safe on macOS once numpy
    has loaded, and spawned workers see the thread caps because they import numpy afresh."""
    saved = {k: os.environ.get(k) for k in _ONE_THREAD}
    os.environ.update({k: "1" for k in _ONE_THREAD})
    try:
        with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initializer, initargs=initargs) as ex:
            yield ex
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
