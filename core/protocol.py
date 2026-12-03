"""Shared random namespaces, L row selection and independent train/test histories."""
from __future__ import annotations
from dataclasses import dataclass
import config
import numpy as np
from .cosmic_2l_core import SimulationConfig, haar_unitary, qam16_modulate, complex_normal, channel_gains
from .ensemble_core import kernel, energy_solution, optimize
MASTER = config.BASE_SEED
CHANNELS = config.CHANNEL_PROFILES
@dataclass(frozen=True)
class PairedConfig(SimulationConfig):
    """Explicit row orientation; equal_payload holds both arms at the L load."""
    sides: int = config.SIDE_VALUES[-1]
    equal_payload: bool = False

    @property
    def lag_count_per_pair(self):
        return self.sides * self.nonzero_lags

    @property
    def cosmic_dimensions(self):
        count = config.BIDIRECTIONAL_LAG_MULTIPLIER if self.equal_payload else self.sides
        return [self.key_dimension - count * self.nonzero_lags * n
                for n in range(self.n_antennas)]

    def to_dict(self):
        result = super().to_dict()
        result['constraint_model'] = 'one_sided_L' if self.sides == config.SIDE_VALUES[0] else 'two_sided_L'
        result['actual_rows_per_pair'] = self.lag_count_per_pair
        result['data_dimension_policy'] = 'equal_L_payload' if self.equal_payload else 'native_budget'
        return result


def rng(kind, *coordinates):
    """Address one random stream without depending on task execution order."""
    return np.random.default_rng(np.random.SeedSequence([MASTER, kind, *map(int, coordinates)]))


def bases_for(c, replicate):
    """Use full Haar draws so shared column prefixes do not change with c."""
    generator = rng(config.RNG_BASIS_TAG, c.n_antennas, c.key_dimension, replicate)
    return [np.eye(c.key_dimension, dtype=complex)] + [
        haar_unitary(generator, c.key_dimension)[:, :r]
        for r in c.parallel_dimensions[1:]]


def train_bases(c, operators, initial, samples, iterations, replicate, key,
                training_block=config.DEFAULT_TRAINING_BLOCK, initialization='random'):
    """Freeze earlier trained bases and fit only independent training histories.

    Random initialization is the primary policy: different replicate matrices
    remain independent starts, rather than silently selecting an identical
    mean-projector initializer. The 'best' policy is a sensitivity control.
    Full-size payloads ensure identical source-symbol prefixes across sides.
    """
    from .ensemble_core import constraints
    source = rng(config.RNG_TRAINING_TAG, c.n_antennas, c.key_dimension, c.auxiliary_margin,
                 replicate, key, training_block)
    payload = source.integers(config.RNG_TRAINING_BIT_LOW, config.RNG_TRAINING_BIT_HIGH,
                              (samples, c.n_antennas, c.key_dimension, config.QAM_BIT_COUNT), dtype=np.int8)
    histories = [[] for _ in range(samples)]
    fixed, logs = [], []
    for n, r in enumerate(c.parallel_dimensions):
        matrices = [constraints(history, operators, n) for history in histories]
        nulls = [kernel(matrix, c.key_dimension)[0] for matrix in matrices]
        if n == config.FIRST_ANTENNA_INDEX:
            D = initial[n]
        else:
            D, stats = optimize(initial[n], nulls, iterations, initialization)
            logs.append(dict(antenna=n+config.FIRST_ANTENNA_LABEL, **stats))
        fixed.append(D)
        for j, (matrix, B) in enumerate(zip(matrices, nulls)):
            d = qam16_modulate(payload[j, n, :r])
            alpha = energy_solution(matrix, D, d, B=B)[0]
            histories[j].append(alpha * np.sqrt(c.energy_per_antenna / np.vdot(alpha, alpha).real))
    return fixed, logs


def heldout(c,key):
    bits=[list(rng(config.RNG_HELDOUT_BITS_TAG,c.n_antennas,c.key_dimension,key,f).integers(
          config.RNG_HELDOUT_BIT_LOW, config.RNG_HELDOUT_BIT_HIGH,
          (c.n_antennas,c.key_dimension,config.QAM_BIT_COUNT),dtype=np.int8)) for f in range(c.frames)]
    noise=np.asarray([complex_normal(rng(config.RNG_HELDOUT_NOISE_TAG,c.n_antennas,c.key_dimension,key,f),
            (len(c.snr_db),c.n_antennas,c.key_dimension)) for f in range(c.frames)])
    channels={profile:np.asarray([channel_gains(profile,c.n_antennas,
           rng(config.RNG_HELDOUT_CHANNEL_TAG,c.n_antennas,c.key_dimension,key,f)) for f in range(c.frames)]) for profile in CHANNELS}
    return bits,noise,channels

def make_operators(keys,L):
    """Triangular exact +lag/-lag blocks; positive lag is the even-indexed row."""
    ks=keys[0].shape[1];operators=[]
    for n in range(len(keys)):
        block=np.zeros((n,config.BIDIRECTIONAL_LAG_MULTIPLIER*L,ks,ks),complex)
        for i in range(n):
            for lag in range(1,L+1):
                block[i,config.BIDIRECTIONAL_LAG_MULTIPLIER*(lag-1)]=keys[i][lag:].conj().T@keys[n][:-lag]
                block[i,config.BIDIRECTIONAL_LAG_MULTIPLIER*(lag-1)+1]=keys[i][:-lag].conj().T@keys[n][lag:]
        operators.append(block)
    return operators
