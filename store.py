"""Save/load study results. Matplotlib-free.

Every top-level entry of a study's result dict goes to its own file:
    data/<study>_<key>_<YYYYMMDD-HHMMSS>.csv   (pandas DataFrame, human readable)
    data/<study>_<key>_<YYYYMMDD-HHMMSS>.pkl   (arrays, maps, scalars, nested dicts)
    data/<study>_meta_<YYYYMMDD-HHMMSS>.json   (profile name, workers, seeds, versions)
The timestamp keeps several runs side by side; loading picks the newest unless a stamp is given.
"""
import json
import pickle
import platform
import re
import time
from pathlib import Path

import config
import pandas as pd

STAMP_RE = re.compile(
    rf'^(?P<study>[a-z]+)_(?P<key>.+)_(?P<stamp>\d{{{config.TIMESTAMP_DATE_DIGITS}}}-\d{{{config.TIMESTAMP_TIME_DIGITS}}})$')


def new_stamp():
    return time.strftime(config.TIMESTAMP_FORMAT)


def save(study, data, directory, stamp, meta=None, table_format='csv'):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    for key, value in data.items():
        base = directory / f'{study}_{key}_{stamp}'
        if isinstance(value, pd.DataFrame):
            if table_format == 'parquet':
                value.to_parquet(base.with_suffix('.parquet'), index=False)   # needs pyarrow
            else:
                value.to_csv(base.with_suffix('.csv'), index=False)
        else:
            with open(base.with_suffix('.pkl'), 'wb') as f:
                pickle.dump(value, f)
    meta = dict(meta or {})
    info = dict(study=study, stamp=stamp, python=platform.python_version(), **meta)
    (directory / f'{study}_meta_{stamp}.json').write_text(
        json.dumps(info, indent=config.SAVED_JSON_INDENT, default=str))
    print(f'[{study}] data saved: {directory}/{study}_*_{stamp}.*', flush=True)


def stamps(study, directory):
    """All stamps available for a study, oldest first."""
    found = set()
    for f in Path(directory).glob(f'{study}_meta_*.json'):
        m = STAMP_RE.match(f.stem)
        if m: found.add(m['stamp'])
    return sorted(found)


def load(study, directory, stamp=None):
    """Return (data dict, meta dict, stamp) or None when nothing is saved."""
    available = stamps(study, directory)
    if stamp is not None and stamp not in available:
        return None
    if not available:
        return None
    stamp = stamp or available[-1]
    data = {}
    for f in Path(directory).glob(f'{study}_*_{stamp}.*'):
        m = STAMP_RE.match(f.stem)
        if not m or m['key'] == 'meta' or f.suffix not in ('.csv', '.parquet', '.pkl'):
            continue
        key = m['key']
        if f.suffix == '.csv':
            data[key] = pd.read_csv(f)
        elif f.suffix == '.parquet':
            data[key] = pd.read_parquet(f)
        else:
            with open(f, 'rb') as fh:
                data[key] = pickle.load(fh)
    # keys that were ints (controls: side 1/2) round-trip as digits
    data = {int(k) if k.isdigit() else k: v for k, v in data.items()}
    meta = json.loads((Path(directory) / f'{study}_meta_{stamp}.json').read_text())
    return data, meta, stamp
