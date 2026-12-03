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
# Communication pipeline selection. "design" uses the optimized D pairing;
# "random" uses the unoptimized random D pairing; "both" computes both.
PIPELINE_MODE = 'both'
# Pipelines drawn by communication plots. This must be a subset of PIPELINE_MODE.
PLOT_PIPELINES = ('design',)
# Pipeline styles provide a color, line style, and marker for overlay plots.
PIPELINE_STYLES = {
    'design': {'linestyle': '-', 'color': '#168b89', 'marker': 'o',
               'linewidth': 1.5, 'markersize': 3},
    'random': {'linestyle': '--', 'color': '#df8737', 'marker': 's',
               'linewidth': 1.5, 'markersize': 3},
}
# Shared styles, labels, and markers for plotted methods and geometries.
PIPELINE_LABEL = {'design': 'Design Pipeline', 'random': 'Random Pipeline'}
PIPELINE_METHOD = {'design': 'designed', 'random': 'random'}
SIDE_VALUES = (1, 2)
SIDE_LABEL = {1: '1L', 2: 'L'}
GEOMETRY_ZERO_INDEX = 0
REFERENCE_SNR_DB = 10.0
FIRST_ANTENNA_LABEL = 1
MAX_PLOT_SNR_DB = 20.0
PLOT_SNR_MARGIN_DB = .5
BER_PLOT_MAX_DB = 10.0
BER_PLOT_MIN_DB = -5.0
BER_PLOT_SAMPLES = 100
STREAM_INDICES = (1, 2)
STREAM_ARRAY_INDICES = (0, 1)
CHANNEL_ORDERING = ('fixed_weak_first', 'fixed_weak_last')
PLOT_CHANNELS = ('equal', 'rayleigh_random')
MARGIN_CHANNELS = ('equal', 'rayleigh_random')
PLOT_CHANNEL_MARKERS = {'equal': 'o', 'rayleigh_random': 's'}
SIDE_LINESTYLES = {1: '-', 2: '--'}
PLOT_METRICS = ('ber', 'goodput')
PLOT_LAYOUTS = {'wide': (1, 2), 'grid2': (2, 2), 'margin': (2, 3),
                'controls': (1, 2), 'pilot': (1, 2),
                'imaging_maps': (1, 3), 'imaging_sens': (1, 2)}
RATIO_BASELINE = 1.0
TEST_RELATIVE_TOLERANCE = 1e-12
TEST_ABSOLUTE_TOLERANCE = 0.0
TEST_DEFAULT_WORKERS = 4
TEST_SERIAL_WORKERS = 1
PLOT_LEGEND_FONTSIZE = 6
PLOT_LINEWIDTH = 1.5
PLOT_MARKERSIZE = 3
PLOT_MARKER_SIZE = 25
PLOT_METHOD_LINESTYLE = '-'
PLOT_ZERO_SHIFT_LINESTYLE = ':'
PLOT_NATIVE_LINESTYLE = '-.'
PLOT_NATIVE_COLOR = '#444'
PLOT_STREAM_LINESTYLE = ':'
PLOT_THEORY_LINESTYLE = '-.'
PLOT_THEORY_COLOR = 'black'
PLOT_TARGET_EDGE_COLOR = 'white'
PLOT_REFERENCE_COLOR = 'gray'

# 16-QAM modulation and AWGN reference parameters.
MODULATION_ORDER = 16
BITS_PER_QAM_AXIS = 2
BITS_PER_SYMBOL = BITS_PER_QAM_AXIS * BITS_PER_QAM_AXIS
QAM_BIT_COUNT = BITS_PER_SYMBOL
BIDIRECTIONAL_LAG_MULTIPLIER = 2
QAM_BIT_WEIGHTS = (2, 1)
QAM_LEVELS_GRAY = (-3.0, -1.0, 3.0, 1.0)
QAM_LEVELS_SORTED = (-3.0, -1.0, 1.0, 3.0)
QAM_DEMAPPER_BITS = ((0, 0), (0, 1), (1, 1), (1, 0))
QAM_NORMALIZATION_ENERGY = 10.0
SHANNON_POWER_OFFSET = 1.0
POWER_MAGNITUDE_EXPONENT = 2
QAM_AWGN_EB_RATIO = .8
QAM_BER_COEFFICIENTS = (.75, .5, -.25)
QAM_BER_ARGUMENT_MULTIPLIERS = (1.0, 3.0, 5.0)
Q_FUNCTION_SCALE = .5
COMPLEX_NORMALIZATION = 2.0
CHANNEL_WEAK_POWER_DB = (-12.0, -6.0)
CHANNEL_POWER_NORMALIZATION_EXPONENT = 2.0

# Numerical tolerances and numerical safeguards used by the solvers.
PSEUDOINVERSE_RCOND = 1e-10
FEASIBILITY_TOLERANCE = 1e-8
OVERLAP_EIGENVALUE_FLOOR = 1e-10
OBJECTIVE_EIGENVALUE_FLOOR = 1e-8
RANK_RELATIVE_TOLERANCE = 1.0
OPTIMIZER_GRADIENT_TOLERANCE = 1e-7
OPTIMIZER_ACCEPTANCE_TOLERANCE = 1e-10
OPTIMIZER_STEP_NORMALIZATION_FLOOR = 1.0
OPTIMIZER_INITIAL_COST = 0.0
OPTIMIZER_INITIAL_MINIMUM_EIGENVALUE = 1.0
OPTIMIZER_INITIALIZATION_OPTIONS = ('random', 'mean_projector')
COMPLEX_GRADIENT_FACTOR = 2.0
CONSTRAINT_RESIDUAL_NORM_FLOOR = 1e-30
OPTIMIZER_LINE_SEARCH_STEPS = (1.0, .3, .1, .03, .01, .003, .001)
ASSERTION_TOLERANCE = 1e-8
IMAGE_NUMERICAL_FLOOR = 1e-30
ARRAY_SPACING_TOLERANCE = 1e-12

# Statistics and communication metric summaries.
COMMUNICATION_FRAME_PREFIXES = (16, 32)

# Plot appearance: consistent output scale and typography.
PLOT_MARKER = 'o'
PLOT_COLORBAR_SHRINK = .8
PLOT_CAPSIZE = 3
PLOT_ORIGIN = 0.0
PLOT_MAP_TARGET_X = (0.0, 1.0)
PLOT_MAP_TARGET_Y = (50.0, 51.0)
PLOT_IMAGING_DB_FLOOR = 1e-12
PLOT_MATPLOTLIB_DPI = 300
PLOT_FONT_SIZE = 9
PLOT_TITLE_FONT_SIZE = 9
PLOT_LABEL_FONT_SIZE = 9
PLOT_TICK_FONT_SIZE = 8
PLOT_DEFAULT_LEGEND_FONT_SIZE = 8
PLOT_OVERRIDE_FONT_SIZE = 10
PLOT_EMBEDDED_FONT_TYPE = 42
PLOT_CHANNEL_LINESTYLES = {'equal': '-', 'rayleigh_random': '--'}
PLOT_REFERENCE_LINESTYLE = ':'
PLOT_REFERENCE_MARKER = 'x'

# Independent deterministic random-stream tags used by protocol and imaging.
RNG_BASIS_TAG = 20
RNG_TRAINING_TAG = 30
RNG_HELDOUT_BITS_TAG = 40
RNG_HELDOUT_NOISE_TAG = 50
RNG_HELDOUT_CHANNEL_TAG = 60
RNG_TRAINING_BIT_LOW = 0
RNG_TRAINING_BIT_HIGH = 2
RNG_HELDOUT_BIT_LOW = 0
RNG_HELDOUT_BIT_HIGH = 2
CHANNEL_PROFILES = ('equal', 'rayleigh_random', 'fixed_weak_first', 'fixed_weak_last')

# Solver iteration controls, data thresholds, and numerical domain limits.
DEFAULT_OPTIMIZER_ITERATIONS = 12
DEFAULT_OPTIMIZER_INITIALIZATION = 'best'
MINIMUM_POSITIVE_ANTENNAS = 2
MINIMUM_POSITIVE_DIMENSION = 0
NUMERICAL_ZERO = 0.0
KEY_CACHE_SIZE = 2
DEFAULT_KEY_INDEX = 0
DEFAULT_TRAINING_BLOCK = 0
DEFAULT_SAMPLE_COUNT = 16
DEFAULT_STEP_COUNT = 12
CONTROL_BASELINE_KEY = 0
CONTROL_BASELINE_LABEL = 'T16 / 12 steps / Gaussian'
DEFAULT_SCENE_CACHE_SIZE = 1
SQUARED_MAGNITUDE_EXPONENT = POWER_MAGNITUDE_EXPONENT
FIRST_ANTENNA_INDEX = 0
UNIT_SCALE = 1.0
HERMITIAN_AVERAGE_DIVISOR = 2.0
ZERO_OVERLAP_RANK = 0
GRID_ENDPOINT_INCLUSIVE = 1
FFT_HALF_SPLIT_DIVISOR = 2
FIRST_INTERPOLATION_WEIGHT = 1.0
WORKER_MINIMUM = 1
MINIMUM_PARALLEL_TASK_COUNT = 1
PROGRESS_FIRST_TASK = 1
NATIVE_REFERENCE_REPLICATE = -1
FINGERPRINT_CACHE_SIZE = 1
CODE_FINGERPRINT_LENGTH = 12
CHECKPOINT_KEY_LENGTH = 16
PLOT_SIDE_MARKERS = {1: 'o', 2: 's'}
IMAGING_REFERENCE_WEAK = (1.0, 51.0)
IMAGING_STRONG_TARGET = (0.0, 50.0, 1.0, 0.0)
IMAGING_ZERO_SHIFT_SIDE = 0
# Short figure labels for the one-sided and second side configurations.
# S02 / S07 only exist at these points: there is no 20-dB trial.
COMMUNICATION_SNR = (-5., 0., 5., 10., 15.)     # dB, communication study
SNR_MODES = ('ebn0', 'total_received_snr')
PILOT_SNR = tuple(float(n) for n in range(-5, 11))  # dB, pilot study
RAW_ECHO_SNR = (-30., -20., -10., 0., 10., 20.)     # dB, imaging raw-echo noise (not the comm. axis)
WEAK_RCS = (-40., -30., -20., -10.)                  # dB, weak-target RCS relative to strong one
# Table printed for the "eight requested setups": (ID, N, Ks, L, Delta, channel)
# SETUPS = [('P3', 12, 96, 3, 12, 'rayleigh_random'),
#           ('P4', 12, 96, 3, 12, 'fixed_weak_first'), 
#           ('C2', 12, 96, 3, 12, 'fixed_weak_last'),
#           ('P6', 16, 128, 3, 14, 'rayleigh_random')]

SETUPS = [('P8', 15, 900, 27, 12, 'rayleigh_random'),
          ('P9', 15, 900, 27, 12, 'fixed_weak_first'), 
          ('P10', 15, 900, 27, 12, 'fixed_weak_last'),
          ('P11', 8, 1000, 27, 14, 'rayleigh_random')]

# Imaging scene: targets are (x, y, amplitude, phase); positions in metres.
STRONG_TARGET = (0., 50., 1., 0.)
WEAK_TARGET_POS = (1., 51., 1., 0.)             # weak-target transfer function (amplitude 1)
WEAK_TARGET_AMP = .1                            # weak amplitude in the primary map
IMAGING_ANTENNAS, IMAGING_KS, IMAGING_LAGS, IMAGING_DELTA = 15, 900, 27, 12
IMAGING_WAVE_LENGTH = 3000
IMAGING_CONFIG_NAME = 'MIMO15_L6_D12'
IMAGING_ENERGY_PER_ANTENNA = 1.0
IMAGING_ZERO_SNR_DB = 0.0
IMAGING_ZERO_SHIFT_BASELINE_REPLICATES = (-1, 0)
IMAGING_BASELINE_FRAME_INDEX = 0
IMAGING_ZERO_SHIFT_REPLICATE = -2
IMAGING_SCENE_REFERENCE_KEY = 0
IMAGING_MAP_MAX_INITIAL = 0.0
IMAGING_BITS_LOW = 0
IMAGING_BITS_HIGH = 2
# SAR waveform, array, image grid, and target-mask settings.
IMAGING_N_TX = 15
IMAGING_N_RX = 15
IMAGING_CARRIER_HZ = 77e9
IMAGING_BANDWIDTH_HZ = 200e6
IMAGING_PULSE_SECONDS = 67.5e-6
IMAGING_OVERSAMPLING = 8
IMAGING_X_LIMITS_M = (-2., 2.)
IMAGING_Y_LIMITS_M = (48., 52.)
IMAGING_TARGET_AZIMUTH_RADIUS_M = .5
IMAGING_TARGET_RANGE_RADIUS_M = .8
IMAGING_WEAK_AZIMUTH_RADIUS_M = .35
IMAGING_WEAK_RANGE_RADIUS_M = .45
IMAGING_RING_AZIMUTH_RADIUS_M = .9
IMAGING_RING_RANGE_RADIUS_M = 1.1
# Amplitude propagation reference distance and two-way gain normalization.
IMAGING_REFERENCE_DISTANCE_M = 50.
IMAGING_GAIN_NORMALIZATION = 2500.
IMAGING_FFT_PADDING_SAMPLES = 64
IMAGING_RANGE_MARGIN_M = 3.0
IMAGING_RECORD_PADDING_SAMPLES = 8
IMAGING_KEEP_SAMPLE_OVERSAMPLING = 2.0
UNIT_ELLIPSE_BOUNDARY = 1.0

# ---------------------------------------------------------------- Monte-Carlo profiles
# Extract geometries from SETUPS: (N, Ks, L, Delta)
_FULL_GEOMS = [(N, Ks, L, Delta) for _, N, Ks, L, Delta, _ in SETUPS]
# Geometry tuple = (N antennas, Ks, L nonzero lags, Delta margin); "G" tuples below = (N, L, Delta).
PROFILES = {
    'full': dict(                                # the report protocol
        comm_geometries=_FULL_GEOMS,             # geometries swept in communication study
        comm_frames=64,                          # held-out frames per trial
        comm_starts=tuple(range(-1, 20)),        # replicates; -1 = Native COSMIC reference
        samples=16, steps=12,                    # training samples T and optimizer steps
        central=0,                               # SETUPS index used by S02/S03/S07/S04
        first=3,                                 # SETUPS index used by S01
        s09=(3, 0),                              # SETUPS indices for the two S09 panels
        pilot=dict(geometry=_FULL_GEOMS[0], frames=64, deltas=(2, 4, 6, 8, 10, 12, 14, 18, 20, 24, 30, 40),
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
        central=0, first=0, s09=(0, 0),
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
FIG_DPI = 800                                    # PNG resolution of saved figures
LEGEND_FS, LEGEND_FS_SMALL, LEGEND_FS_TINY = 7, 6.5, 6
FIGSIZE = dict(wide=(10, 4), grid2=(10, 7), margin=(12, 7), controls=(12, 5),
               pilot=(10, 4), imaging_maps=(12, 4), imaging_sens=(12, 4.5))
IMAGING_DB_RANGE = (-50, 0)                      # colour limits of S06 maps (dB)
IMAGING_CMAP = 'turbo'

# matplotlib rcParams (IEEE-style). Applied first, then RCPARAMS_OVERRIDE (as in the original run.py).
RCPARAMS = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": PLOT_FONT_SIZE, "axes.labelsize": PLOT_LABEL_FONT_SIZE,
    "axes.titlesize": PLOT_TITLE_FONT_SIZE,
    "xtick.labelsize": PLOT_TICK_FONT_SIZE, "ytick.labelsize": PLOT_TICK_FONT_SIZE,
    "legend.fontsize": PLOT_DEFAULT_LEGEND_FONT_SIZE,
    "pdf.fonttype": PLOT_EMBEDDED_FONT_TYPE, "ps.fonttype": PLOT_EMBEDDED_FONT_TYPE,
    "axes.unicode_minus": False, "savefig.dpi": PLOT_MATPLOTLIB_DPI, "savefig.bbox": "tight",
}
RCPARAMS_OVERRIDE = {'font.size': PLOT_OVERRIDE_FONT_SIZE,
                     'axes.spines.top': False, 'axes.spines.right': False}

# ---- Saved numerical results -------------------------------------------------
DATA_DIR = ROOT / 'data'   # CSV (tables) + pickle (arrays/maps) per study; CLI --data overrides

# ---- Output formats -----------------------------------------------------------
PLOT_FORMATS = ('png', 'pdf',)   # any matplotlib format: png, pdf, svg, eps, tiff ... (CLI --formats overrides)

# ---- Saved-data table format, checkpoints -------------------------------------
DATA_TABLE_FORMAT = 'csv'                        # 'csv' (readable) or 'parquet' (smaller/faster, needs pyarrow)
CHECKPOINT_DIR = DATA_DIR / 'checkpoints'        # per-task results used by --resume
TIMESTAMP_DATE_DIGITS = 8
TIMESTAMP_TIME_DIGITS = 6
SAVED_JSON_INDENT = 2
TIMESTAMP_FORMAT = '%Y%m%d-%H%M%S'
ELAPSED_TIME_PRECISION = 0
