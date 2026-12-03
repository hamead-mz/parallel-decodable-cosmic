"""Shared, matplotlib-free helpers (safe and cheap to import inside worker processes)."""
from __future__ import annotations
import config  # noqa: F401  (must be first: pins BLAS threads)
import hashlib
import pickle
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache
import numpy as np
from constants import PERCENT_CONVERSION_FACTOR
from core.cosmic_2l_core import build_keys, qam16_modulate
from core.ensemble_core import transmit
from core.protocol import PairedConfig, rng, bases_for, train_bases, heldout, make_operators
from core import metrics


def configuration(geometry, frames, side, snr=config.COMMUNICATION_SNR):
    n, ks, lags, delta = geometry
    return PairedConfig(f'N{n}_Ks{ks}_L{lags}_D{delta}', n, ks, lags, delta,
                        frames, tuple(snr), config.BASE_SEED, sides=side)


def operators_for(keys, lags):
    # Only the triangular blocks are allocated; no N-by-N dense operator cache.
    return make_operators(keys, lags)


def select_side(operators, side):
    return operators if side == config.SIDE_VALUES[-1] else [block[:, ::config.BIDIRECTIONAL_LAG_MULTIPLIER] for block in operators]


@lru_cache(maxsize=config.KEY_CACHE_SIZE)
def _full_operators(geometry, frames, key, snr):
    c = configuration(geometry, frames, config.SIDE_VALUES[-1], snr)
    keys = build_keys(c, rng(config.KEY_RNG_TAG, c.n_antennas, c.key_dimension, key))
    return c, operators_for(keys, c.nonzero_lags)


def setup(geometry, frames, key, snr, side):
    """(config, operators) for one side; keys/operators are cached per worker process."""
    c, full = _full_operators(tuple(geometry), frames, key, tuple(snr))
    return replace(c, sides=side), select_side(full, side)


def trial(c, operators, rep, key=config.DEFAULT_KEY_INDEX,
          samples=config.DEFAULT_SAMPLE_COUNT, steps=config.DEFAULT_STEP_COUNT,
          block=config.DEFAULT_TRAINING_BLOCK,
          initialization='random', communication=True, candidate_methods=None):
    """One Native reference or a paired Random/Designed start; no file writes."""
    if rep == config.NATIVE_REFERENCE_REPLICATE:
        methods = {'cosmic': None}
    else:
        initial = bases_for(c, rep)
        candidate_methods = tuple(candidate_methods or ('random', 'designed'))
        methods = {}
        if 'random' in candidate_methods:
            methods['random'] = initial
        if 'designed' in candidate_methods:
            designed, _ = train_bases(c, operators, initial, samples, steps, rep, key,
                                      block, initialization)
            methods['designed'] = designed
    bits, noise, channels = heldout(c, key)
    rows, frames, antennas, streams = [], [], [], []
    for method, bases in methods.items():
        native = method == 'cosmic'
        dimensions = c.cosmic_dimensions if native else c.parallel_dimensions
        coefficients, scales = [], []
        for f, source in enumerate(bits):
            data = [qam16_modulate(b[:r]) for b, r in zip(source, dimensions)]
            alpha, gamma, diagnostics = transmit(c, operators, bases, data, native)
            # Fail explicitly if the actual constraints or fixed-energy budget fail.
            assert max(d['constraint_residual'] for d in diagnostics) < config.ASSERTION_TOLERANCE
            assert max(d['data_leakage'] for d in diagnostics) < config.ASSERTION_TOLERANCE
            assert max(abs(d['transmitted_energy'] - c.energy_per_antenna) for d in diagnostics) < config.ASSERTION_TOLERANCE
            coefficients.append(alpha); scales.append(gamma)
            frames.append(dict(method=method, frame=f, replicate=rep, sides=c.sides,
                               auxiliary_energy=sum(d['auxiliary_energy'] for d in diagnostics)))
        if communication:
            metrics.SNR = tuple(c.snr_db)
            cr, ar, raw = metrics.communication_metrics(c, operators, bases, coefficients,
                                    np.asarray(scales), bits, noise, channels, native)
            rows.extend(dict(method=method, replicate=rep, sides=c.sides, **r)
                        for r in cr if r['frames'] == c.frames)
            antennas.extend(dict(method=method, replicate=rep, sides=c.sides, **r) for r in ar)
            if native:
                errors = raw['ebn0_equal_bit_errors']
                for i, snr in enumerate(c.snr_db):
                    for n in config.STREAM_ARRAY_INDICES:
                        streams.append(dict(sides=c.sides, antenna=n + config.FIRST_ANTENNA_LABEL, snr_db=snr,
                            ber=errors[:, i, n].sum() / (c.frames * config.BITS_PER_SYMBOL * dimensions[n])))
    return rows, frames, antennas, streams


# ---- Checkpointing (resume an interrupted run) ----------------------------------
_CKPT = {'dir': None}


def set_checkpoint_dir(path):
    """Enable per-task checkpoints under `path` (None disables)."""
    _CKPT['dir'] = Path(path) if path else None


@lru_cache(maxsize=config.FINGERPRINT_CACHE_SIZE)
def code_fingerprint():
    """Hash of the computing code (common, data_*, core/). Editing it invalidates checkpoints."""
    h = hashlib.sha1()
    root = Path(__file__).resolve().parent
    files = [root / 'common.py', root / 'config.py', *sorted(root.glob('data_*.py')),
             *sorted((root / 'core').rglob('*.py'))]
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:config.CODE_FINGERPRINT_LENGTH]


def _ckpt_path(label, task):
    key = hashlib.sha1(repr(task).encode()).hexdigest()[:config.CHECKPOINT_KEY_LENGTH]
    return _CKPT['dir'] / label / f'{code_fingerprint()}_{key}.pkl'


def clear_checkpoints(label):
    if _CKPT['dir'] and (_CKPT['dir'] / label).exists():
        shutil.rmtree(_CKPT['dir'] / label)


def run_parallel(fn, tasks, workers, label=''):
    """Run fn(task) for all tasks; results returned IN TASK ORDER (deterministic merge).

    workers<=1 -> serial. Otherwise a process pool (fn must be a top-level function).
    Tasks are independent and every RNG is seeded from task arguments, so results do not
    depend on the worker count or scheduling.
    If a checkpoint dir is set, each finished task is stored on disk and skipped on re-run."""
    tasks = list(tasks)
    out = [None] * len(tasks)
    todo = []
    for i, t in enumerate(tasks):
        f = _ckpt_path(label, t) if _CKPT['dir'] else None
        if f is not None and f.exists():
            try:
                with open(f, 'rb') as fh:
                    out[i] = pickle.load(fh)
                continue
            except Exception:
                pass                                   # corrupt/partial file: recompute
        todo.append(i)
    if len(todo) < len(tasks):
        print(f'[{label}] resumed {len(tasks) - len(todo)}/{len(tasks)} tasks from checkpoints', flush=True)

    def done(i, result):
        out[i] = result
        if _CKPT['dir']:
            f = _ckpt_path(label, tasks[i]); f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix('.tmp')
            with open(tmp, 'wb') as fh:
                pickle.dump(result, fh)
            tmp.replace(f)                             # atomic: no half-written checkpoint

    if workers <= config.WORKER_MINIMUM or len(todo) <= config.MINIMUM_PARALLEL_TASK_COUNT:
        for i in todo:
            done(i, fn(tasks[i]))
        return out
    with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as pool:
        futures = {pool.submit(fn, tasks[i]): i for i in todo}
        for k, fut in enumerate(as_completed(futures), config.PROGRESS_FIRST_TASK):
            done(futures[fut], fut.result())           # re-raises worker exceptions here
            print(f'[{label}] {k}/{len(todo)} tasks done', flush=True)
    return out



def by_geom(df, g):
    """Filter a result frame to geometry g = (N, L, Delta) or SETUPS[g] if g is int."""
    if isinstance(g, int):
        _, N, Ks, L, Delta, _ = config.SETUPS[g]
        g = (N, L, Delta)
    return df[(df.N == g[0]) & (df.L == g[1]) & (df.delta == g[2])]


def reduction(frames):
    import pandas as pd
    z = pd.DataFrame(frames).groupby(['replicate', 'method']).auxiliary_energy.mean().unstack()
    return PERCENT_CONVERSION_FACTOR * (config.RATIO_BASELINE - z.designed / z.random)


def ci(values):
    values = np.asarray(values)
    draws = np.random.default_rng(config.CI_SEED).choice(
        values, (config.CI_DRAWS, len(values)), replace=True).mean(axis=1)
    return values.mean(), *np.quantile(draws, config.CI_QUANTILES)

