#!/usr/bin/env python3
"""Check that results do not depend on the worker count (quick profile).

    python test_workers_equal.py                 # all studies, workers 1 vs 4
    python test_workers_equal.py pilot 2         # one study, workers 1 vs 2
Exit code 0 = identical, 1 = mismatch.
"""
import config  # noqa: F401  (first: pins BLAS threads)
import importlib
import sys
import numpy as np
import pandas as pd


def same(a, b, path=''):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=False,
                                      rtol=config.TEST_RELATIVE_TOLERANCE,
                                      atol=config.TEST_ABSOLUTE_TOLERANCE)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), f'{path}: keys differ'
        for k in a: same(a[k], b[k], f'{path}/{k}')
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f'{path}: length differs'
        for i, (x, y) in enumerate(zip(a, b)): same(x, y, f'{path}[{i}]')
    elif isinstance(a, np.ndarray):
        np.testing.assert_allclose(a, b, rtol=config.TEST_RELATIVE_TOLERANCE,
                                   atol=config.TEST_ABSOLUTE_TOLERANCE, err_msg=path)
    else:
        assert a == b, f'{path}: {a!r} != {b!r}'


def main():
    studies = [sys.argv[1]] if len(sys.argv) > 1 else ['communication', 'pilot', 'controls', 'imaging']
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else config.TEST_DEFAULT_WORKERS
    P = config.PROFILES['quick']
    ok = True
    for s in studies:
        mod = importlib.import_module(f'data_{s}')
        a = mod.compute(P, config.TEST_SERIAL_WORKERS); b = mod.compute(P, workers)
        try:
            same(a, b); print(f'OK    {s}: workers 1 == {workers}')
        except AssertionError as e:
            ok = False; print(f'FAIL  {s}: {e}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
