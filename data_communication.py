"""Data for S01, S02, S03, S04, S07, S09 (one shared Monte-Carlo sweep).

Parallel unit: (geometry, side, replicate)."""
import config
import numpy as np
import pandas as pd
from common import setup, trial, run_parallel


def _task(arg):
    P, geometry, side, rep, first = arg
    c, ops = setup(geometry, P['comm_frames'], 0, config.COMMUNICATION_SNR, side)
    print(f'communication {geometry}, {side}L, start {rep}', flush=True)
    rows, _, ar, sr = trial(c, ops, rep, samples=P['samples'], steps=P['steps'])
    meta = dict(N=c.n_antennas, L=c.nonzero_lags, delta=c.auxiliary_margin)
    return ([dict(**meta, **r) for r in rows], [dict(**meta, **r) for r in ar], sr if first else [])


def compute(P, workers):
    geoms = P['comm_geometries']
    tasks = [(P, g, side, rep, g == geoms[0]) for g in geoms for side in (1, 2) for rep in P['comm_starts']]
    res = run_parallel(_task, tasks, workers, 'communication')
    curves = pd.DataFrame([r for a, _, _ in res for r in a])
    assert np.allclose(curves.goodput, curves.raw_rate * (1 - curves.ser))
    return dict(curves=curves,
                antennas=pd.DataFrame([r for _, b, _ in res for r in b]),
                streams=pd.DataFrame([r for _, _, s in res for r in s]))


def print_tables(curves):
    print('\nEight requested setups (both L and 2L):', flush=True)
    print(pd.DataFrame(config.SETUPS, columns=['ID', 'N', 'Ks', 'L', 'Delta', 'channel'])
          .assign(K=lambda q: q.N * q.Ks, Es=lambda q: q.Ks).to_string(index=False))
    q = curves[(curves.snr_mode == 'ebn0') & (curves.snr_db == 10)]
    print('\nBER at reference Eb/N0=10 dB:', flush=True)
    print(q.groupby(['N', 'L', 'delta', 'sides', 'channel', 'method']).ber.mean().to_string())
    q = curves[(curves.snr_mode == 'total_received_snr') & (curves.snr_db == 10)]
    print('\nWeighted SE and raw rate at block SNR=10 dB:', flush=True)
    print(q.groupby(['N', 'L', 'delta', 'sides', 'channel', 'method'])[['effective_se', 'raw_rate']].mean().to_string())
