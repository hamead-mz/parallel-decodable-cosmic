#!/usr/bin/env python3
"""COSMIC studies: orchestrator only. Data -> data_*.py, plots -> plot_*.py, settings -> config.py.

Examples:
    python run.py --quick --workers 1                 # smoke test, serial
    python run.py --workers 14 --formats png pdf      # full run: compute, save data, plot
    python run.py --compute-only                      # compute and save data, no plots
    python run.py --plot-only                         # re-plot newest saved data (no computing)
    python run.py --plot-only --study pilot --stamp 20261123-153012 --formats svg
    python run.py --list-data                         # show saved runs
"""
import config  # must be first: pins BLAS threads to 1 per process
import argparse
import time
from pathlib import Path

import json
import shutil
import store
import common
# Names re-exported for profile_trial.py
from common import configuration, operators_for, select_side, trial  # noqa: F401
from core.cosmic_2l_core import build_keys  # noqa: F401
from core.protocol import rng  # noqa: F401

STUDIES = ('communication', 'pilot', 'controls', 'imaging')


def _plot(study, data, out, P):
    """Draw every figure of one study from its data dict."""
    if study == 'communication':
        import data_communication, plot_s01_ber, plot_s02_se, plot_s03_ordering
        import plot_s04_margin, plot_s07_communication, plot_s09_throughput
        data_communication.print_tables(data['curves'])
        for m in (plot_s01_ber, plot_s02_se, plot_s03_ordering, plot_s04_margin,
                  plot_s07_communication, plot_s09_throughput):
            m.plot(data, out, P)
    elif study == 'pilot':
        import plot_s05_pilot; plot_s05_pilot.plot(data, out, P)
    elif study == 'controls':
        import plot_s08_controls; plot_s08_controls.plot(data, out, P)
    elif study == 'imaging':
        import plot_s06_imaging; plot_s06_imaging.plot(data, out, P)


def _compute(study, P, workers):
    import importlib
    return importlib.import_module(f'data_{study}').compute(P, workers)


def config_snapshot():
    """All upper-case, JSON-friendly settings of config.py (stored beside each saved run)."""
    snap = {}
    for k in dir(config):
        if k.isupper() and k not in ('PROFILES',):
            try:
                json.dumps(getattr(config, k), default=str); snap[k] = getattr(config, k)
            except TypeError:
                snap[k] = repr(getattr(config, k))
    return snap


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--study', choices=['all', *STUDIES], default='all')
    p.add_argument('--quick', action='store_true', help='Reduced run; NOT the report protocol.')
    p.add_argument('--workers', type=int, default=config.WORKERS,
                   help=f'Worker processes ({config.WORKER_MINIMUM} = serial).')
    p.add_argument('--output', type=Path, default=config.OUTPUT_DIR, help='Plot directory.')
    p.add_argument('--data', type=Path, default=config.DATA_DIR, help='Saved-data directory.')
    p.add_argument('--data-format', choices=['csv', 'parquet'], default=config.DATA_TABLE_FORMAT,
                   help='Table format of saved data (parquet needs pyarrow).')
    p.add_argument('--resume', action='store_true',
                   help='Checkpoint every finished task and reuse checkpoints of an interrupted run.')
    p.add_argument('--keep-checkpoints', action='store_true', help='Do not delete checkpoints after success.')
    p.add_argument('--formats', nargs='+', default=list(config.PLOT_FORMATS),
                   help='Plot formats, e.g. png pdf svg eps.')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--compute-only', action='store_true', help='Compute and save data; no plots.')
    mode.add_argument('--plot-only', action='store_true', help='Load saved data and plot; no computing.')
    mode.add_argument('--list-data', action='store_true', help='List saved data runs and exit.')
    p.add_argument('--stamp', help='With --plot-only: use this saved run (default: newest per study).')
    args = p.parse_args()
    studies = STUDIES if args.study == 'all' else (args.study,)

    if args.list_data:
        for s in studies:
            print(s, ':', ', '.join(store.stamps(s, args.data)) or '(none)')
        return

    if not args.compute_only:
        from plot_utils import apply_style, set_formats  # matplotlib only in the parent process
        apply_style(); set_formats(args.formats)
        args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.plot_only:
        for s in studies:
            loaded = store.load(s, args.data, args.stamp)
            if loaded is None:
                print(f'[{s}] no saved data in {args.data}; skipped', flush=True); continue
            data, meta, stamp = loaded
            print(f'[{s}] plotting saved run {stamp} (profile={meta.get("profile")})', flush=True)
            _plot(s, data, args.output, config.PROFILES[meta.get('profile', 'full')])
    else:
        profile = 'quick' if args.quick else 'full'
        P = config.PROFILES[profile]
        workers = max(config.WORKER_MINIMUM, args.workers)
        if args.quick:
            print('QUICK VALIDATION: reduced budget; not report estimates.', flush=True)
        print(f'workers={workers}', flush=True)
        stamp = store.new_stamp()
        common.set_checkpoint_dir(config.CHECKPOINT_DIR if args.resume else None)
        meta = dict(profile=profile, workers=workers, fingerprint=common.code_fingerprint(),
                    config=config_snapshot(), profile_settings=P)
        for s in studies:
            data = _compute(s, P, workers)
            store.save(s, data, args.data, stamp, meta=meta, table_format=args.data_format)
            if args.resume and not args.keep_checkpoints:
                common.clear_checkpoints(s)
            if not args.compute_only:
                _plot(s, data, args.output, P)
    print(f'Completed in {time.time() - t0:.{config.ELAPSED_TIME_PRECISION}f} s.', flush=True)


if __name__ == '__main__':
    main()
