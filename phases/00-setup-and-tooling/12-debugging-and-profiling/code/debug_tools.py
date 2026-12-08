"""Phase 0, Lesson 12: Standalone Python and NumPy debugging and profiling toolkit."""

from __future__ import annotations

import cProfile
import io
import logging
import math
import pstats
import sys
import time
import tracemalloc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def debug_print(name: str, values) -> None:
    if HAS_NUMPY:
        arr = np.asarray(values)
        has_nan = bool(np.isnan(arr).any())
        has_inf = bool(np.isinf(arr).any())
        finite = arr[np.isfinite(arr)]
        lo = float(finite.min()) if finite.size else float("nan")
        hi = float(finite.max()) if finite.size else float("nan")
        mean = float(finite.mean()) if finite.size else float("nan")
        print(
            f"  {name}: shape={arr.shape}, dtype={arr.dtype}, "
            f"min={lo:.4f}, max={hi:.4f}, mean={mean:.4f}, "
            f"nan={has_nan}, inf={has_inf}"
        )
    else:
        flat = list(values)
        has_nan = any(math.isnan(x) for x in flat)
        has_inf = any(math.isinf(x) for x in flat)
        finite = [x for x in flat if math.isfinite(x)]
        lo = min(finite) if finite else float("nan")
        hi = max(finite) if finite else float("nan")
        mean = (sum(finite) / len(finite)) if finite else float("nan")
        print(
            f"  {name}: len={len(flat)}, min={lo:.4f}, max={hi:.4f}, "
            f"mean={mean:.4f}, nan={has_nan}, inf={has_inf}"
        )


def assert_finite(name: str, values) -> None:
    if HAS_NUMPY:
        arr = np.asarray(values)
        if not np.isfinite(arr).all():
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            raise ValueError(
                f"{name} contains non-finite values: nan={n_nan}, inf={n_inf}"
            )
    else:
        n_nan = sum(1 for x in values if math.isnan(x))
        n_inf = sum(1 for x in values if math.isinf(x))
        if n_nan or n_inf:
            raise ValueError(
                f"{name} contains non-finite values: nan={n_nan}, inf={n_inf}"
            )


def check_same_shape(name_a: str, a, name_b: str, b) -> None:
    shape_a = np.asarray(a).shape if HAS_NUMPY else (len(a),)
    shape_b = np.asarray(b).shape if HAS_NUMPY else (len(b),)
    if shape_a != shape_b:
        raise ValueError(
            f"Shape mismatch: {name_a} has shape {shape_a}, "
            f"expected {shape_b} to match {name_b}"
        )


def check_split_overlap(train_ids, test_ids) -> set:
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        print(f"  DATA LEAKAGE: {len(overlap)} shared IDs: {sorted(overlap)[:5]}")
    else:
        print("  Split check OK: 0 overlapping IDs between train and test")
    return overlap


class Timer:
    def __init__(self, label: str) -> None:
        self.label = label
        self.start = 0.0

    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        elapsed = time.perf_counter() - self.start
        print(f"  [{self.label}] {elapsed * 1000:.2f} ms")


def timed_call(label: str, fn, *args):
    with Timer(label):
        return fn(*args)


def demo_print_debugging() -> None:
    print("\n--- 1. Array Inspection (debug_print) ---")
    if HAS_NUMPY:
        rng = np.random.default_rng(42)
        batch = rng.normal(loc=0.0, scale=1.0, size=(32, 16))
        debug_print("clean batch", batch)
        corrupted = batch.copy()
        corrupted[0, 0] = float("nan")
        debug_print("corrupted batch", corrupted)
    else:
        sample = [0.2, -1.1, 0.5, 1.4]
        debug_print("clean list", sample)
        debug_print("corrupted list", [0.2, float("nan"), 0.5])


def demo_broadcasting_trap() -> None:
    print("\n--- 2. Silent Shape & Broadcasting Check ---")
    if not HAS_NUMPY:
        print("  NumPy not installed; checking list length equality.")
        try:
            check_same_shape("preds", [1.0, 2.0, 3.0], "targets", [1.0, 2.0])
        except ValueError as err:
            print(f"  Caught mismatch: {err}")
        return

    preds_col = np.array([[1.0], [2.0], [3.0], [4.0]])  # (4, 1)
    targets_1d = np.array([1.0, 2.0, 3.0, 4.0])         # (4,)
    accidental = preds_col - targets_1d
    print(f"  (4, 1) - (4,) silently produced shape {accidental.shape} instead of (4,)")
    try:
        check_same_shape("preds_col", preds_col, "targets_1d", targets_1d)
    except ValueError as err:
        print(f"  Caught before broadcast: {err}")


def demo_nan_guard() -> None:
    print("\n--- 3. Non-Finite Value Guard (NaN / Inf) ---")
    clean = [0.1, 0.5, 1.2]
    assert_finite("clean_scores", clean)
    print("  clean_scores passed assert_finite")

    bad = [0.1, float("nan"), float("inf")]
    try:
        assert_finite("bad_scores", bad)
    except ValueError as err:
        print(f"  Caught non-finite values: {err}")


def demo_split_leakage() -> None:
    print("\n--- 4. Train/Test Overlap Check ---")
    check_split_overlap(range(0, 80), range(80, 100))
    check_split_overlap(range(0, 82), range(80, 100))


def demo_timing_and_cprofile() -> None:
    print("\n--- 5. Timing & cProfile Breakdown ---")

    def parse_and_average(n: int) -> float:
        raw_lines = [f"{i * 0.25},{i * 0.5}" for i in range(n)]
        parsed = [float(line.split(",")[0]) for line in raw_lines]
        return sum(parsed) / len(parsed)

    timed_call("parse_and_average(40_000)", parse_and_average, 40_000)

    prof = cProfile.Profile()
    prof.runcall(parse_and_average, 40_000)
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("cumtime").print_stats(5)
    for line in buf.getvalue().strip().splitlines()[:8]:
        print(f"  {line}")


def demo_memory_tracking() -> None:
    print("\n--- 6. Peak Memory Tracking (tracemalloc) ---")
    tracemalloc.start()
    table = [[float(i + j) for j in range(200)] for i in range(500)]
    current, peak = tracemalloc.get_traced_memory()
    print(f"  Current: {current / 1e6:.2f} MB | Peak: {peak / 1e6:.2f} MB")
    snapshot = tracemalloc.take_snapshot()
    print("  Top 3 allocating lines:")
    for stat in snapshot.statistics("lineno")[:3]:
        print(f"    {stat}")
    del table
    tracemalloc.stop()


def demo_logging_and_pdb() -> None:
    print("\n--- 7. Structured Logging & Conditional Breakpoint Pattern ---")
    logger.info("Pipeline started: rows=10000, features=16")
    logger.warning("Zero-variance feature detected in column 4")
    print("  Conditional pdb guard for iterative loops:")
    print("    if not np.isfinite(batch).all():")
    print("        breakpoint()  # inspect batch.shape, min/max, and step in pdb")


def main() -> int:
    print("=" * 60)
    print("  AI Debugging and Profiling Toolkit (Phase 0, Lesson 12)")
    print("=" * 60)
    demo_print_debugging()
    demo_broadcasting_trap()
    demo_nan_guard()
    demo_split_leakage()
    demo_timing_and_cprofile()
    demo_memory_tracking()
    demo_logging_and_pdb()
    print("\n" + "=" * 60)
    print("  All checks complete.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
