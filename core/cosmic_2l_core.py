"""16-QAM, energy/dimension definitions and channel gains; pure in-memory functions."""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
import numpy as np
from scipy.special import erfc
@dataclass(frozen=True)
class SimulationConfig:
    name: str
    n_antennas: int
    key_dimension: int
    nonzero_lags: int
    auxiliary_margin: int
    frames: int
    snr_db: tuple[float, ...]
    seed: int
    channel_profile: str = "equal"
    snr_mode: str = "total_received_snr"
    waveform_length: int | None = None
    target_energy_per_antenna: float | None = None
    pinv_rcond: float = 1e-10
    feasibility_tolerance: float = 1e-8

    @property
    def K(self) -> int:
        if self.waveform_length is not None:
            return self.waveform_length
        return self.n_antennas * self.key_dimension

    @property
    def energy_per_antenna(self) -> float:
        if self.target_energy_per_antenna is not None:
            return self.target_energy_per_antenna
        return float(self.key_dimension)

    @property
    def bits_per_symbol(self) -> int:
        return 4

    @property
    def lag_count_per_pair(self) -> int:
        return 2 * self.nonzero_lags

    @property
    def nominal_constraint_counts(self) -> list[int]:
        return [
            self.lag_count_per_pair * n for n in range(self.n_antennas)
        ]

    @property
    def cosmic_dimensions(self) -> list[int]:
        return [
            self.key_dimension - constraint_count
            for constraint_count in self.nominal_constraint_counts
        ]

    @property
    def parallel_dimensions(self) -> list[int]:
        return [
            self.key_dimension
            if n == 0
            else self.cosmic_dimensions[n] - self.auxiliary_margin
            for n in range(self.n_antennas)
        ]

    @property
    def cosmic_raw_rate(self) -> float:
        return self.bits_per_symbol * sum(self.cosmic_dimensions) / self.K

    @property
    def parallel_raw_rate(self) -> float:
        return self.bits_per_symbol * sum(self.parallel_dimensions) / self.K

    @property
    def normalized_constraint_load(self) -> float:
        return self.nominal_constraint_counts[-1] / self.key_dimension

    def validate(self) -> None:
        if self.n_antennas < 2:
            raise ValueError("At least two antennas are required.")
        if self.key_dimension <= 0 or self.nonzero_lags <= 0:
            raise ValueError("K_s and L must be positive.")
        if self.n_antennas * self.key_dimension > self.K:
            raise ValueError("N*K_s must not exceed K.")
        if self.auxiliary_margin < 0:
            raise ValueError("Delta must be nonnegative.")
        if min(self.cosmic_dimensions) <= 0:
            raise ValueError("The 2L COSMIC dimension must stay positive.")
        if min(self.parallel_dimensions) <= 0:
            raise ValueError("The 2L parallel dimension must stay positive.")
        if self.frames <= 0 or not self.snr_db:
            raise ValueError("Frames and SNR values must be nonempty.")
        if self.energy_per_antenna <= 0:
            raise ValueError("Waveform energy must be positive.")
        if self.snr_mode not in {"total_received_snr", "ebn0"}:
            raise ValueError(
                "snr_mode must be 'total_received_snr' or 'ebn0'."
            )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload.update(
            {
                "waveform_length_resolved": self.K,
                "target_energy_per_antenna_resolved": self.energy_per_antenna,
                "constraint_model": "bidirectional_2L",
                "nominal_constraint_counts": self.nominal_constraint_counts,
                "cosmic_dimensions": self.cosmic_dimensions,
                "parallel_dimensions": self.parallel_dimensions,
                "cosmic_raw_rate_bits_per_channel_use": self.cosmic_raw_rate,
                "parallel_raw_rate_bits_per_channel_use": self.parallel_raw_rate,
                "normalized_last_stream_constraint_load": self.normalized_constraint_load,
            }
        )
        return payload


def complex_normal(
    rng: np.random.Generator, shape: tuple[int, ...]
) -> np.ndarray:
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ) / np.sqrt(2.0)


def haar_unitary(rng: np.random.Generator, dimension: int) -> np.ndarray:
    matrix = complex_normal(rng, (dimension, dimension))
    q_matrix, r_matrix = np.linalg.qr(matrix)
    diagonal = np.diag(r_matrix)
    phases = np.ones_like(diagonal, dtype=complex)
    nonzero = np.abs(diagonal) > np.finfo(float).tiny
    phases[nonzero] = diagonal[nonzero] / np.abs(diagonal[nonzero])
    return q_matrix * phases.conj()[None, :]


def qam16_modulate(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.int8)
    if bits.ndim != 2 or bits.shape[1] != 4:
        raise ValueError("16-QAM bits must have shape (symbols, 4).")
    indices_i = 2 * bits[:, 0] + bits[:, 1]
    indices_q = 2 * bits[:, 2] + bits[:, 3]
    levels = np.array([-3.0, -1.0, 3.0, 1.0])
    return (levels[indices_i] + 1j * levels[indices_q]) / np.sqrt(10.0)


def qam16_demodulate(symbols: np.ndarray) -> np.ndarray:
    scaled = np.asarray(symbols) * np.sqrt(10.0)
    levels = np.array([-3.0, -1.0, 1.0, 3.0])
    level_bits = np.array(
        [[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.int8
    )
    indices_i = np.argmin(
        np.abs(scaled.real[:, None] - levels[None, :]), axis=1
    )
    indices_q = np.argmin(
        np.abs(scaled.imag[:, None] - levels[None, :]), axis=1
    )
    return np.column_stack((level_bits[indices_i], level_bits[indices_q]))


def theoretical_ber_16qam(ebn0_db: np.ndarray) -> np.ndarray:
    """Exact Gray-coded square 16-QAM BER in complex AWGN.

    The familiar first term alone is a nearest-neighbour approximation.  The
    two additional terms matter at the lowest Eb/N0 values in the paper plot.
    """
    ebn0_linear = 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10.0)
    argument = np.sqrt(0.8 * ebn0_linear)

    def q_function(value: np.ndarray) -> np.ndarray:
        return 0.5 * erfc(value / np.sqrt(2.0))

    return (
        0.75 * q_function(argument)
        + 0.5 * q_function(3.0 * argument)
        - 0.25 * q_function(5.0 * argument)
    )


def canonicalize_columns(matrix: np.ndarray) -> np.ndarray:
    result = matrix.copy()
    for column in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, column])))
        value = result[pivot, column]
        if np.abs(value) > 0:
            result[:, column] *= np.exp(-1j * np.angle(value))
    return result


def channel_gains(
    profile: str, n_antennas: int, rng: np.random.Generator
) -> np.ndarray:
    if profile == "equal":
        gains = np.ones(n_antennas, dtype=complex)
    elif profile in {"fixed_weak_first", "fixed_weak_last"}:
        power_db = np.zeros(n_antennas)
        power_db[: min(2, n_antennas)] = [-12.0, -6.0][:n_antennas]
        if profile == "fixed_weak_last":
            power_db = power_db[::-1]
        gains = np.sqrt(10.0 ** (power_db / 10.0)).astype(complex)
    elif profile in {
        "rayleigh_random",
        "rayleigh_weak_first",
        "rayleigh_strong_first",
    }:
        gains = complex_normal(rng, (n_antennas,))
        if profile != "rayleigh_random":
            order = np.argsort(np.abs(gains))
            if profile == "rayleigh_strong_first":
                order = order[::-1]
            gains = gains[order]
    else:
        raise ValueError(f"Unknown channel profile: {profile}")

    # All profiles have the same total channel power.  This isolates imbalance
    # and decoding order from a trivial change in average received SNR.
    gains = gains / np.sqrt(np.mean(np.abs(gains) ** 2))
    return gains


def build_keys(config, rng):
    """Same randomized unitary-DFT blocks, avoiding an unnecessary K-by-K allocation."""
    row_phases=np.exp(2j*np.pi*rng.random(config.K))
    column_phases=np.exp(2j*np.pi*rng.random(config.K))
    permutation=rng.permutation(config.K)
    rows=np.arange(config.K)[:,None]
    keys=[]
    for n in range(config.n_antennas):
        start=n*config.key_dimension;stop=start+config.key_dimension
        block=np.exp(2j*np.pi*rows*permutation[None,start:stop]/config.K)/np.sqrt(config.K)
        keys.append(row_phases[:,None]*block*column_phases[None,start:stop])
    return keys
