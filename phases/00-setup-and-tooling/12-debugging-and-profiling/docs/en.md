# Debugging and Profiling

> The worst numerical bugs do not crash. They run silently on bad inputs and print plausible numbers.

**Type:** Build
**Language:** Python
**Prerequisites:** Phase 0, Lessons [01](../../01-dev-environment/docs/en.md), [06](../../06-python-environments/docs/en.md), and [09](../../09-data-management/docs/en.md)
**Time:** ~75 minutes

## Learning Objectives

- Inspect array shapes, dtypes, value ranges, and `NaN` or `Inf` entries with targeted `debug_print` checks and conditional `breakpoint()` calls
- Replace ad-hoc prints in long runs with timestamped `logging` to both console and disk
- Profile execution time and memory allocations using `time.perf_counter()`, `cProfile`, `line_profiler`, and `tracemalloc`
- Detect silent data and numerical bugs: accidental `(N,)` vs `(N, 1)` broadcasting, `NaN`/`Inf` propagation, integer dtype truncation, and train/test data overlap

## The Problem

Numerical and data pipelines fail differently from web applications. A broken web handler usually raises an exception and prints a stack trace. A broken numerical script can run for hours, burn cloud compute, and finish with exit code 0 while producing meaningless numbers. No exception fired because an array broadcast silently to the wrong shape, a division produced `NaN`, or test records leaked into the training split.

You need lightweight debugging and profiling habits that expose silent numerical bugs and resource bottlenecks before long runs start.

## The Concept

Debugging numerical Python code works across three layers:

```mermaid
graph TD
    L3["3. Pipeline Integrity & Bottlenecks<br/>Split overlap, CPU time, peak memory"] --> L2
    L2["2. Array Sanity<br/>Shapes, dtypes, value ranges, NaN and Inf"] --> L1
    L1["1. Standard Python Execution<br/>Breakpoints, structured logging, VS Code debugger"]
```

Check from the bottom up. Confirm execution state and array shapes on one small batch first. Verify that splits do not overlap, then profile time and memory before scaling up.

```figure
s0-flame-hot
```

## Build It

### Part 1: Targeted Array Inspection (`debug_print`)

In numerical code, one structured summary prints shape, dtype, bounds, and `NaN` or `Inf` flags together. That beats stepping line by line:

```python
import numpy as np


def debug_print(name, arr):
    arr = np.asarray(arr)
    has_nan = bool(np.isnan(arr).any())
    has_inf = bool(np.isinf(arr).any())
    finite = arr[np.isfinite(arr)]
    lo = float(finite.min()) if finite.size else float("nan")
    hi = float(finite.max()) if finite.size else float("nan")
    mean = float(finite.mean()) if finite.size else float("nan")
    print(
        f"{name}: shape={arr.shape}, dtype={arr.dtype}, "
        f"min={lo:.4f}, max={hi:.4f}, mean={mean:.4f}, "
        f"nan={has_nan}, inf={has_inf}"
    )
```

Call `debug_print` right after loading a batch or transforming features, then remove or disable it once shapes and ranges match expectations.

### Part 2: Conditional Breakpoints (`breakpoint()` and `pdb`)

Stepping through every iteration of a 10,000-step loop is impractical. Trigger Python's built-in `breakpoint()` only when an invariant breaks:

```python
def normalize_batch(batch, step):
    denom = batch.std(axis=0)
    scaled = (batch - batch.mean(axis=0)) / denom

    if np.isnan(scaled).any() or np.isinf(scaled).any():
        breakpoint()  # pause only on the failing batch

    return scaled
```

At the `(Pdb)` prompt, inspect live variables directly:

- `p step` to see which iteration failed
- `p batch.shape, denom.shape` to verify dimensions
- `p np.where(denom == 0)` to find zero-variance columns causing `0 / 0`
- `c` to continue execution, or `q` to abort

### Part 3: Structured Logging

When a script runs unattended inside `tmux`, terminal output scrolls away. Write timestamped log records to both stdout and a file:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

logger.info("Loaded dataset: rows=%d, cols=%d", 50000, 128)
logger.warning("Zero-variance column at index %d", 14)
logger.error("NaN detected at batch %d, stopping run", 42)
```

### Part 4: Timing Code Sections

Measure where wall-clock time goes before optimizing anything. Always use `time.perf_counter()`, which offers the highest resolution monotonic clock in Python:

```python
import time


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        elapsed = time.perf_counter() - self.start
        print(f"[{self.label}] {elapsed:.4f}s")


def timed_call(label, fn, *args):
    with Timer(label):
        return fn(*args)
```

A frequent finding in AI pipelines is that reading CSV files or parsing JSON strings on CPU takes more time than the matrix math itself. Converting inputs to Parquet or binary arrays ([Lesson 09](../../09-data-management/docs/en.md)) fixes an I/O bottleneck that faster hardware cannot solve.

### Part 5: Function and Line Profiling (`cProfile` and `line_profiler`)

When a script is slow and you do not know which function is responsible, run Python's built-in `cProfile` sorted by cumulative time:

```bash
python3 -m cProfile -s cumtime your_script.py | head -n 25
```

Once `cProfile` identifies the slow function, inspect individual lines with `line_profiler` inside your active `.venv`:

```bash
uv pip install line_profiler
```

Decorate the target function with `@profile` and run `kernprof -l -v your_script.py` to see exact time spent per line.

### Part 6: Memory Profiling (`tracemalloc` and `memory_profiler`)

Track peak Python heap allocations by file and line number with standard-library `tracemalloc`:

```python
import tracemalloc

tracemalloc.start()

rows = [list(range(1000)) for _ in range(5000)]
matrix = np.ones((2000, 2000), dtype=np.float64)

current, peak = tracemalloc.get_traced_memory()
print(f"Current: {current / 1e6:.2f} MB, Peak: {peak / 1e6:.2f} MB")

snapshot = tracemalloc.take_snapshot()
for stat in snapshot.statistics("lineno")[:5]:
    print(stat)

tracemalloc.stop()
```

For line-by-line process RSS growth across external C extensions, install `memory_profiler` (`uv pip install memory_profiler`), decorate the target function with `@profile`, and run `python3 -m memory_profiler your_script.py`. On an NVIDIA GPU host, pair this with `nvidia-smi` (Lessons [03](../../03-gpu-setup-and-cloud/docs/en.md) and [10](../../10-terminal-and-shell/docs/en.md)) to monitor device VRAM alongside host RAM. (For PyTorch training loops and GPU OOM playbooks, see [Phase 03, Lesson 13](../../../03-deep-learning-core/13-debugging-neural-networks/docs/en.md).)

### Part 7: Four Silent Numerical and Data Bugs

#### 1. Accidental Broadcasting (`(N,)` vs `(N, 1)`)

Subtracting a 1D vector of shape `(4,)` from a column vector of shape `(4, 1)` does **not** raise a shape error. NumPy broadcasts both dimensions into a `(4, 4)` matrix of all pairwise differences:

```python
preds = np.array([[1.0], [2.0], [3.0], [4.0]])  # shape (4, 1)
targets = np.array([1.0, 2.0, 3.0, 4.0])        # shape (4,)

diff = preds - targets
print(diff.shape)  # (4, 4) — silent bug! Expected (4, 1) or (4,)
```

Assert expected shapes explicitly (`assert preds.shape == targets.shape`) at function boundaries so rank mismatches fail immediately.

#### 2. `NaN` and `Inf` Propagation

One `0.0 / 0.0` or `np.log(0.0)` produces `NaN` or `-Inf`, which then infects every downstream sum and mean without raising an exception:

```python
def assert_finite(name, arr):
    arr = np.asarray(arr)
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ValueError(f"{name} contains non-finite values: nan={n_nan}, inf={n_inf}")
```

#### 3. Silent Integer Dtype Truncation

Writing floating-point updates into an integer array silently truncates decimals toward zero:

```python
counts = np.array([1, 2, 3])     # dtype is int64
counts[0] = 0.75                 # silently stored as 0!
```

Pass `dtype=np.float64` (or `np.float32`) explicitly whenever creating arrays that hold continuous features or weights.

#### 4. Train/Test Split Overlap (Data Leakage)

Duplicate records shared between training and test splits inflate evaluation scores while failing on real unseen inputs:

```python
def check_split_overlap(train_ids, test_ids):
    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise ValueError(f"Split leakage: {len(overlap)} IDs appear in both train and test")
```

Also watch for **temporal leakage** (using future records to predict the past): always sort time-ordered data by timestamp before splitting rather than shuffling randomly.

### Part 8: VS Code Interactive Debugger (`debugpy`)

To inspect arrays visually with clickable breakpoints and a watch pane, create `.vscode/launch.json` using the `debugpy` extension from [Lesson 08](../../08-editor-setup/docs/en.md):

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Debug Current Script",
            "type": "debugpy",
            "request": "launch",
            "program": "${file}",
            "console": "integratedTerminal",
            "justMyCode": false
        }
    ]
}
```

Click the editor gutter to set a breakpoint, press `F5`, and evaluate array expressions such as `arr.shape` or `np.isnan(arr).sum()` in the Debug Console.

## Use It

Apply this five-step checklist whenever a numerical script misbehaves or runs slowly:

1. **Check shapes and dtypes on one batch**: Call `debug_print` and `assert a.shape == b.shape` to rule out silent `(N,)` vs `(N, 1)` broadcasting and integer truncation.
2. **Verify split isolation**: Run `check_split_overlap` on record IDs before computing statistics or evaluating results.
3. **Fail fast on non-finite numbers**: Guard iterative loops with `assert_finite` or a conditional `breakpoint()` to stop on the exact step where `NaN` or `Inf` first appears.
4. **Log long runs to disk**: Write timestamped `logging` output to a file so overnight `tmux` runs leave an audit trail.
5. **Measure before optimizing**: Time data loading versus computation with `perf_counter()` and `cProfile`, and check peak memory with `tracemalloc`.

## Ship It

Run the standalone debugging and profiling toolkit from the repository root:

```bash
python3 phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py
```

See `outputs/prompt-debug-ai-code.md` for a structured prompt that helps diagnose silent numerical and data bugs.

## Exercises

1. Run `debug_tools.py` and inspect each section. Modify `demo_nan_guard` to pass `0.0` into `np.log` and confirm `assert_finite` reports `-Inf`.
2. Reproduce the `(N, 1)` minus `(N,)` broadcasting bug on a 1,000-element vector, observe the `(1000, 1000)` memory blowup with `tracemalloc`, and fix it with `.reshape(-1)` or shape assertions.
3. Profile a script that parses 50,000 CSV rows and computes column means using `python3 -m cProfile -s cumtime`. Compare parsing time against arithmetic time.
4. Drop a conditional `breakpoint()` inside a loop over batches where batch 37 contains a zero denominator, and use `pdb` commands (`p`, `c`, `q`) to locate the bad column index.

### Hints

**Exercise 1.** Run `python3 phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py` first. Then call `assert_finite("log_test", np.log(np.array([1.0, 0.0])))` inside a `try`/`except ValueError` block and verify that `inf=1` appears in the error message.

**Exercise 2.** Allocate `a = np.ones((1000, 1))` and `b = np.ones((1000,))` inside `tracemalloc.start()`. `a - b` allocates an 8 MB `(1000, 1000)` `float64` array, whereas `a.squeeze(-1) - b` allocates only 8 KB.

**Exercise 3.** Generate rows in memory or a temporary CSV file, run `python3 -m cProfile -s cumtime script.py | head -n 20`, and compare cumulative time in `csv` / `float` parsing against `numpy.mean`.

**Exercise 4.** Guard `breakpoint()` with `if (denom == 0).any():`. At `(Pdb)`, type `p step` and `p np.where(denom == 0)` to print the exact batch and column index, then `q` to exit.
