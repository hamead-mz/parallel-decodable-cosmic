"""Central settings for every study and every figure.

IMPORT THIS MODULE FIRST in every entry point / worker module: it pins BLAS/OpenMP to one
thread per process (must happen before numpy loads). Parallelism comes from processes.
"""
import os
import sys

# ---------------------------------------------------------------- threading / runtime
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')          # 1 BLAS thread per worker process
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True

from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / 'figures'                   # where PNGs are written (CLI --output overrides)

# Number of worker processes. Profile showed 14 physical / 20 logical cores; numpy-bound
# work gains little from hyper-threads, so default = physical cores. CLI --workers overrides.
# 1 => fully serial (no process pool, easiest to debug).
WORKERS = 14

# ---------------------------------------------------------------- random seeds / statistics
BASE_SEED = 2026101801      # seed field of PairedConfig
KEY_RNG_TAG = 10            # first argument of rng(...) when drawing key matrices
SOURCE_RNG_TAG = 83         # rng tag for imaging source bits
NOISE_RNG_TAG = 84          # rng tag for imaging raw noise
CI_SEED = 4071              # bootstrap seed (S08)
CI_DRAWS = 6000             # bootstrap resamples (S08)
CI_QUANTILES = (.025, .975) # 95 % confidence interval

# ---------------------------------------------------------------- sweeps
# S02 / S07 only exist at these points: there is no 20-dB trial.
COMMUNICATION_SNR = (-5., 0., 5., 10., 15.)     # dB, communication study
PILOT_SNR = tuple(float(n) for n in range(-5, 11))  # dB, pilot study
RAW_ECHO_SNR = (-30., -20., -10., 0., 10., 20.)     # dB, imaging raw-echo noise (not the comm. axis)
WEAK_RCS = (-40., -30., -20., -10.)                  # dB, weak-target RCS relative to strong one
# Table printed for the "eight requested setups": (ID, N, Ks, L, Delta, channel)
SETUPS = [('P1', 8, 64, 3, 8, 'equal'), ('C1', 8, 64, 2, 8, 'equal'),
          ('P2', 12, 96, 3, 12, 'equal'), ('P3', 12, 96, 3, 12, 'rayleigh_random'),
          ('P4', 12, 96, 3, 12, 'fixed_weak_first'), ('C2', 12, 96, 3, 12, 'fixed_weak_last'),
          ('P5', 16, 128, 3, 14, 'equal'), ('P6', 16, 128, 3, 14, 'rayleigh_random')]

# Imaging scene: targets are (x, y, amplitude, phase); positions in metres.
STRONG_TARGET = (0., 50., 1., 0.)
WEAK_TARGET_POS = (1., 51., 1., 0.)             # weak-target transfer function (amplitude 1)
WEAK_TARGET_AMP = .1                            # weak amplitude in the primary map
IMAGING_ANTENNAS, IMAGING_KS, IMAGING_LAGS, IMAGING_DELTA = 15, 200, 6, 12
IMAGING_WAVE_LENGTH = 3000

# ---------------------------------------------------------------- Monte-Carlo profiles
_FULL_GEOMS = ([(8, 64, 3, 8), (8, 64, 2, 8)] + [(12, 96, 3, d) for d in (2, 4, 6, 8, 10, 12, 14)]
               + [(16, 128, 3, 14)])
# Geometry tuple = (N antennas, Ks, L nonzero lags, Delta margin); "G" tuples below = (N, L, Delta).
PROFILES = {
    'full': dict(                                # the report protocol
        comm_geometries=_FULL_GEOMS,             # geometries swept in communication study
        comm_frames=64,                          # held-out frames per trial
        comm_starts=tuple(range(-1, 20)),        # replicates; -1 = Native COSMIC reference
        samples=16, steps=12,                    # training samples T and optimizer steps
        central=(12, 3, 12),                     # G used by S02/S03/S07/S04
        first=(8, 3, 8),                         # G used by S01
        s09=((8, 3, 8), (12, 3, 12)),            # G of the two S09 panels
        pilot=dict(geometry=(12, 96, 3, 12), frames=12, deltas=(2, 4, 6, 8, 10, 12, 14),
                   starts=2, samples=8, steps=8),
        controls=dict(geometry=(12, 96, 3, 12), frames=64, keys=(0, 1, 2),
                      starts_key0=20, starts_other=8, samples=16, steps=12,
                      variant_count=4,           # replicates used for the setting variants
                      # (label, samples, steps, training block, initialization)
                      variants=[('T8 / 12 steps', 8, 12, 0, 'random'), ('T32 / 12 steps', 32, 12, 0, 'random'),
                                ('Best random/spectral init.', 16, 12, 0, 'best'),
                                ('T16 / 24 steps', 16, 24, 0, 'random'),
                                ('Training seed 1', 16, 12, 1, 'random'), ('Training seed 2', 16, 12, 2, 'random'),
                                ('Training seed 3', 16, 12, 3, 'random')]),
        imaging=dict(frames=4, grid_step=.025, starts=tuple(range(-1, 8)), samples=16, steps=12),
    ),
    'quick': dict(                               # smoke test, NOT report estimates
        comm_geometries=[(4, 24, 2, 4)], comm_frames=2, comm_starts=(-1, 0), samples=2, steps=1,
        central=(4, 2, 4), first=(4, 2, 4), s09=((4, 2, 4), (4, 2, 4)),
        pilot=dict(geometry=(4, 24, 2, 4), frames=2, deltas=(4,), starts=1, samples=2, steps=1),
        controls=dict(geometry=(4, 24, 2, 4), frames=2, keys=(0, 1, 2), starts_key0=1, starts_other=1,
                      samples=2, steps=1, variant_count=1,
                      variants=[('T8 / 12 steps', 2, 1, 0, 'random'), ('T32 / 12 steps', 2, 1, 0, 'random'),
                                ('Best random/spectral init.', 2, 1, 0, 'best'),
                                ('T16 / 24 steps', 2, 1, 0, 'random'),
                                ('Training seed 1', 2, 1, 1, 'random'), ('Training seed 2', 2, 1, 2, 'random'),
                                ('Training seed 3', 2, 1, 3, 'random')]),
        imaging=dict(frames=1, grid_step=.1, starts=(-1, 0), samples=2, steps=1),
    ),
}

# ---------------------------------------------------------------- plotting
COL = {'cosmic': '#36577c', 'random': '#df8737', 'designed': '#168b89'}   # method colours
LABEL = {'cosmic': 'Native COSMIC', 'random': 'Random D', 'designed': 'Designed (Eq.40)'}
ZERO_SHIFT_COLOR = '#444'
GRID_ALPHA = .2
FIG_DPI = 170                                    # PNG resolution of saved figures
LEGEND_FS, LEGEND_FS_SMALL, LEGEND_FS_TINY = 7, 6.5, 6
FIGSIZE = dict(wide=(10, 4), grid2=(10, 7), margin=(12, 7), controls=(12, 5),
               pilot=(10, 4), imaging_maps=(12, 4), imaging_sens=(12, 4.5))
IMAGING_DB_RANGE = (-50, 0)                      # colour limits of S06 maps (dB)
IMAGING_CMAP = 'turbo'

# matplotlib rcParams (IEEE-style). Applied first, then RCPARAMS_OVERRIDE (as in the original run.py).
RCPARAMS = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,       # embed TrueType (IEEE requirement)
    "axes.unicode_minus": False, "savefig.dpi": 300, "savefig.bbox": "tight",
}
RCPARAMS_OVERRIDE = {'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}

# ---- Saved numerical results -------------------------------------------------
DATA_DIR = ROOT / 'data'   # CSV (tables) + pickle (arrays/maps) per study; CLI --data overrides

# ---- Output formats -----------------------------------------------------------
PLOT_FORMATS = ('png',)   # any matplotlib format: png, pdf, svg, eps, tiff ... (CLI --formats overrides)

# ---- Saved-data table format, checkpoints -------------------------------------
DATA_TABLE_FORMAT = 'csv'                        # 'csv' (readable) or 'parquet' (smaller/faster, needs pyarrow)
CHECKPOINT_DIR = DATA_DIR / 'checkpoints'        # per-task results used by --resume
