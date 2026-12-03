"""Data for S01, S02, S03, S04, S07, S09 (one shared Monte-Carlo sweep).

Parallel unit: (geometry, side, replicate)."""
import config
import numpy as np
import pandas as pd
from common import setup, trial, run_parallel


def _task(arg):
    P, geometry, side, rep, first = arg
    c, ops = setup(geometry, P['comm_frames'], config.DEFAULT_KEY_INDEX, config.COMMUNICATION_SNR, side)
    print(f'communication {geometry}, {side}L, start {rep}', flush=True)
    candidate_methods = tuple(
        method for pipeline, method in config.PIPELINE_METHOD.items()
        if config.PIPELINE_MODE in (pipeline, 'both'))
    rows, _, ar, sr = trial(c, ops, rep, samples=P['samples'], steps=P['steps'],
                            candidate_methods=candidate_methods)
    meta = dict(N=c.n_antennas, L=c.nonzero_lags, delta=c.auxiliary_margin)
    return ([dict(**meta, **r) for r in rows], [dict(**meta, **r) for r in ar], sr if first else [])


def compute(P, workers):
    if config.PIPELINE_MODE not in ('design', 'random', 'both'):
        raise ValueError("PIPELINE_MODE must be 'design', 'random', or 'both'.")
    if not config.PLOT_PIPELINES or len(set(config.PLOT_PIPELINES)) != len(config.PLOT_PIPELINES):
        raise ValueError('PLOT_PIPELINES must contain one or more unique pipeline names.')
    if not set(config.PLOT_PIPELINES).issubset(
            {'design', 'random'} if config.PIPELINE_MODE == 'both' else {config.PIPELINE_MODE}):
        raise ValueError('PLOT_PIPELINES must be a subset of the computed pipelines.')
    geoms = P['comm_geometries']
    tasks = [(P, g, side, rep, g == geoms[config.GEOMETRY_ZERO_INDEX])
             for g in geoms for side in config.SIDE_VALUES for rep in P['comm_starts']]
    res = run_parallel(_task, tasks, workers, 'communication')
    curves = pd.DataFrame([r for a, _, _ in res for r in a])
    assert np.allclose(curves.goodput, curves.raw_rate * (config.RATIO_BASELINE - curves.ser))
    antennas = pd.DataFrame([r for _, b, _ in res for r in b])
    streams = pd.DataFrame([r for _, _, s in res for r in s])

    # Each pipeline has its own tables so stored results retain the selection
    # even when one pipeline is not plotted. When both are selected, each is
    # evaluated against identical channel and noise realizations.
    all_results = {'curves': curves, 'antennas': antennas, 'streams': streams}
    pipelines = {}
    for pipeline, candidate_method in (('design', 'designed'), ('random', 'random')):
        if config.PIPELINE_MODE not in (pipeline, 'both'):
            continue
        tables = {}
        for name, frame in all_results.items():
            if name == 'streams':
                tables[name] = frame.copy()
            else:
                tables[name] = frame[frame.method.isin(('cosmic', candidate_method))].copy()
        pipelines[pipeline] = tables
    # Legacy top-level tables follow the configured plot selection.
    selected = pipelines[config.PLOT_PIPELINES[0]]
    return {**selected, **pipelines}


def print_tables(curves):
    print('\nEight requested setups (both side configurations):', flush=True)
    print(pd.DataFrame(config.SETUPS, columns=['ID', 'N', 'Ks', 'L', 'Delta', 'channel'])
          .assign(K=lambda q: q.N * q.Ks, Es=lambda q: q.Ks).to_string(index=False))
    q = curves[(curves.snr_mode == 'ebn0') & (curves.snr_db == config.REFERENCE_SNR_DB)]
    print(f'\nBER at reference Eb/N0={config.REFERENCE_SNR_DB:g} dB:', flush=True)
    print(q.groupby(['N', 'L', 'delta', 'sides', 'channel', 'method']).ber.mean().to_string())
    q = curves[(curves.snr_mode == 'total_received_snr') & (curves.snr_db == config.REFERENCE_SNR_DB)]
    print(f'\nWeighted SE and raw rate at block SNR={config.REFERENCE_SNR_DB:g} dB:', flush=True)
    print(q.groupby(['N', 'L', 'delta', 'sides', 'channel', 'method'])[['effective_se', 'raw_rate']].mean().to_string())
