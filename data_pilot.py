"""Data for S05 (pilot / raw correction energy). Parallel unit: (Delta, side, replicate)."""
import config
import pandas as pd
from dataclasses import replace
from common import setup, trial, run_parallel


def _task(arg):
    p, delta, side, rep = arg
    c, ops = setup(p['geometry'], p['frames'], config.DEFAULT_KEY_INDEX, config.PILOT_SNR, side)
    c = replace(c, auxiliary_margin=delta)
    print(f'pilot Delta={delta}, {side}L, start {rep}', flush=True)
    rr, ff, _, _ = trial(c, ops, rep, samples=p['samples'], steps=p['steps'], initialization='best')
    return [dict(delta=delta, **r) for r in rr], [dict(delta=delta, **f) for f in ff]


def compute(P, workers):
    p = P['pilot']
    tasks = [(p, d, s, r) for d in p['deltas'] for s in config.SIDE_VALUES for r in range(p['starts'])]
    res = run_parallel(_task, tasks, workers, 'pilot')
    return dict(rows=pd.DataFrame([r for a, _ in res for r in a]),
                frames=pd.DataFrame([r for _, b in res for r in b]))
