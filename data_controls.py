"""Data for S08 (controls). Parallel unit: one trial = (kind, side, key|variant, replicate)."""
import config
from common import setup, trial, run_parallel, reduction


def _task(arg):
    p, kind, side, which, rep = arg
    key = which if kind == 'key' else config.DEFAULT_KEY_INDEX
    c, ops = setup(p['geometry'], p['frames'], key, config.COMMUNICATION_SNR, side)
    if kind == 'key':
        print(f'controls {side}L, key {key}, start {rep}', flush=True)
        _, ff, _, _ = trial(c, ops, rep, key, samples=p['samples'], steps=p['steps'], communication=False)
    else:
        label, samples, steps, block, init = p['variants'][which]
        print(f'controls {side}L, {label}, start {rep}', flush=True)
        _, ff, _, _ = trial(c, ops, rep, key, samples=samples, steps=steps, block=block,
                            initialization=init, communication=False)
    return ff


def compute(P, workers):
    p = P['controls']
    tasks = []
    for side in config.SIDE_VALUES:
        for key in p['keys']:
            for rep in range(p['starts_key0'] if key == config.CONTROL_BASELINE_KEY else p['starts_other']):
                tasks.append((p, 'key', side, key, rep))
        for v in range(len(p['variants'])):
            for rep in range(p['variant_count']):
                tasks.append((p, 'var', side, v, rep))
    res = run_parallel(_task, tasks, workers, 'controls')
    out = {}
    for side in config.SIDE_VALUES:
        keyed = {k: [] for k in p['keys']}
        var = {v: [] for v in range(len(p['variants']))}
        for t, ff in zip(tasks, res):
            if t[2] != side: continue
            (keyed if t[1] == 'key' else var)[t[3]].extend(ff)
        key_results = [reduction(keyed[k]) for k in p['keys']]
        settings = [(config.CONTROL_BASELINE_LABEL,
                     reduction([r for r in keyed[config.CONTROL_BASELINE_KEY]
                                if r['replicate'] < p['variant_count']]))]
        settings += [(p['variants'][v][0], reduction(var[v])) for v in var]
        out[side] = dict(key_results=key_results, setting_results=settings)
    return out
