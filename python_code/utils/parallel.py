"""Process pool for independent work units in one run: sphere-decoder symbol chunks
(evaluate.py) and per-network training (ESCNN per UE, DeepRx per UE, DeepSIC per (RE, UE)).

Worker count: env DEEPOFDM_WORKERS if set, else SLURM_CPUS_PER_TASK, else 1.

  1   -> every caller keeps its original serial code path, unchanged. Results identical to
         before this module existed.
  >=2 -> callers split their work into independent tasks and run them with run_tasks().

Sphere chunks are deterministic, so pooled sphere output is bit-identical to the serial path.
Training tasks each reseed torch from one draw of the parent's torch RNG (task_seed_base) plus
the task index, so a pooled run is deterministic and does not depend on which worker ran which
task. It differs from the 1-worker run, which consumes one shared RNG stream in loop order.

Fork start method only (Linux, CPU). Where fork is unavailable (Windows), or with
DEEPOFDM_POOL_INPROCESS=1, the same tasks run one after another in this process with the same
per-task seeding and the parent RNG restored after each task, so the results equal the pooled
run. Use DEEPOFDM_POOL_INPROCESS=1 to check the pool against an in-process reference.

Set OMP_NUM_THREADS=1 / MKL_NUM_THREADS=1 in the run script when using >=2 workers: forking a
process whose OpenMP thread team is already running can hang the children, and the workers are
what use the extra CPU.
"""
import os
import multiprocessing as mp

import numpy as np
import torch

_TASKS = None
_IN_WORKER = False


def num_workers() -> int:
    """Requested worker count (see module docstring). Always 1 inside a pool worker, so a
    task never opens a nested pool."""
    if _IN_WORKER:
        return 1
    val = os.environ.get('DEEPOFDM_WORKERS') or os.environ.get('SLURM_CPUS_PER_TASK') or '1'
    try:
        n = int(val)
    except ValueError:
        n = 1
    return max(n, 1)


def _init_worker():
    global _IN_WORKER
    _IN_WORKER = True
    torch.set_num_threads(1)


def _run_task(idx):
    return _TASKS[idx]()


def run_tasks(tasks, n_workers: int):
    """Run zero-argument callables and return their results in task order.

    Pooled: the tasks are inherited by the forked workers (nothing is pickled on the way in),
    only results come back. Results must be picklable - return numpy arrays, not tensors
    (see state_to_numpy)."""
    global _TASKS
    in_process = (n_workers < 2 or len(tasks) < 2 or _IN_WORKER
                  or 'fork' not in mp.get_all_start_methods()
                  or os.environ.get('DEEPOFDM_POOL_INPROCESS', '0') == '1')
    if in_process:
        return [task() for task in tasks]
    _TASKS = tasks
    try:
        ctx = mp.get_context('fork')
        with ctx.Pool(processes=min(n_workers, len(tasks)), initializer=_init_worker) as pool:
            return pool.map(_run_task, range(len(tasks)), chunksize=1)
    finally:
        _TASKS = None


def task_seed_base() -> int:
    """One draw from the parent's torch RNG, taken before the tasks start. Advances the parent
    stream by the same amount whether the tasks then run pooled or in-process."""
    return int(torch.randint(0, 2 ** 31 - 1, (1,)).item())


def seeded(fn, seed: int):
    """Wrap a task: seed torch with `seed`, run it, then restore the caller's torch RNG state
    (matters only in-process - in a worker the state is discarded anyway)."""
    def _task():
        saved = torch.get_rng_state()
        torch.manual_seed(seed)
        try:
            return fn()
        finally:
            torch.set_rng_state(saved)
    return _task


def state_to_numpy(model) -> dict:
    """state_dict as numpy arrays, for returning trained weights from a worker. Plain numpy
    avoids torch's shared-memory tensor pickling across processes."""
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def load_numpy_state(model, state: dict):
    """Copy a state_to_numpy() dict into `model` in place (same parameter objects, so
    anything holding references to them stays valid)."""
    model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})


def rows_pooled(fn, H, y, *args, **kwargs):
    """Run a sphere decoder fn(H, y, *args, **kwargs) -> tuple of symbol-major arrays, with
    y's rows (symbols) split into contiguous chunks across the workers, and concatenate the
    outputs along axis 0. Each sphere decoder handles every symbol independently with the same
    QR of H, so the result equals one call on all of y. 1 worker: a plain call."""
    n_workers = num_workers()
    n = y.shape[0]
    if n_workers < 2 or n < 2:
        return fn(H, y, *args, **kwargs)
    bounds = np.linspace(0, n, min(n_workers, n) + 1).astype(int)
    tasks = [(lambda a=a, b=b: fn(H, y[a:b], *args, **kwargs))
             for a, b in zip(bounds[:-1], bounds[1:])]
    outs = run_tasks(tasks, n_workers)
    return tuple(np.concatenate([o[k] for o in outs], axis=0) for k in range(len(outs[0])))
