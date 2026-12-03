"""Actual bit/symbol error counting and Gaussian-reference weighted SE."""
import config
import numpy as np
from constants import DB_POWER_FACTOR, DECIMAL_LOG_BASE
from .cosmic_2l_core import qam16_demodulate
from .ensemble_core import cosmic_receive
SNR = config.COMMUNICATION_SNR
MODES = config.SNR_MODES
def communication_metrics(c, ops, D, alphas, scales, bits, unit_noise, channels, cosmic=False):
    """Count raw bit and symbol errors, prefix rates, and the weighted Gaussian SE reference."""
    rows = []
    antenna_rows = []
    raw = {}
    F = c.frames
    N = c.n_antennas
    dims = c.cosmic_dimensions if cosmic else c.parallel_dimensions
    total_symbols = sum(dims)
    truth = [np.asarray([b[n][:dims[n]] for b in bits]) for n in range(N)]
    for mode in MODES:
        variance = np.asarray([config.UNIT_SCALE / (config.BITS_PER_SYMBOL * DECIMAL_LOG_BASE ** (s / DB_POWER_FACTOR))
                               if mode == 'ebn0' else N * c.energy_per_antenna / c.K /
                               DECIMAL_LOG_BASE ** (s / DB_POWER_FACTOR) for s in SNR])
        for profile, h in channels.items():
            errors = np.zeros((F, len(SNR), N), int)
            symbol_errors = np.zeros_like(errors)
            if cosmic:
                for f in range(F):
                    for si, var in enumerate(variance):
                        estimate = cosmic_receive(c, ops, alphas[f], scales[f], h[f], unit_noise[f, si] * np.sqrt(var))
                        for n, z in enumerate(estimate):
                            diff = qam16_demodulate(z) != truth[n][f]
                            errors[f, si, n] = np.count_nonzero(diff)
                            symbol_errors[f, si, n] = np.count_nonzero(np.any(diff, axis=-1))
            else:
                for n, d in enumerate(dims):
                    projected = np.einsum('ra,fsa->fsr', D[n].conj().T, unit_noise[:, :, n], optimize=True)
                    signal = np.asarray([D[n].conj().T @ alphas[f][n] for f in range(F)])
                    estimates = signal[:, None, :] + projected * np.sqrt(variance)[None, :, None] / (h[:, n, None, None] * scales[:, n, None, None])
                    diff = qam16_demodulate(estimates.reshape(-1)).reshape(F, len(SNR), d, config.QAM_BIT_COUNT) != truth[n][:, None, :, :]
                    errors[:, :, n] = np.count_nonzero(diff, axis=(2, 3))
                    symbol_errors[:, :, n] = np.count_nonzero(np.any(diff, axis=-1), axis=2)
            raw[f'{mode}_{profile}_bit_errors'] = errors
            raw[f'{mode}_{profile}_symbol_errors'] = symbol_errors
            beta = c.key_dimension / c.K
            Pn = c.energy_per_antenna / c.K
            bound = beta * np.sum(np.log2(config.SHANNON_POWER_OFFSET + abs(h[:, None, :]) ** config.POWER_MAGNITUDE_EXPONENT * Pn / (beta * variance[None, :, None])), axis=-1)
            for prefix in sorted(set([*(min(limit, F) for limit in config.COMMUNICATION_FRAME_PREFIXES), F])):
                for si, snr in enumerate(SNR):
                    badbits = int(errors[:prefix, si].sum())
                    badsymbols = int(symbol_errors[:prefix, si].sum())
                    successes = total_symbols - symbol_errors[:prefix, si].sum(axis=-1)
                    rows.append(dict(snr_mode=mode, channel=profile, snr_db=snr, frames=prefix, bit_errors=badbits, total_bits=prefix * config.BITS_PER_SYMBOL * total_symbols, symbol_errors=badsymbols, total_symbols=prefix * total_symbols, ber=badbits / (prefix * config.BITS_PER_SYMBOL * total_symbols), ser=badsymbols / (prefix * total_symbols), goodput=config.BITS_PER_SYMBOL * np.mean(successes) / c.K, effective_se=float(np.mean(bound[:prefix, si] * successes / (N * c.key_dimension))), raw_rate=config.BITS_PER_SYMBOL * total_symbols / c.K))
            si = SNR.index(config.REFERENCE_SNR_DB)
            for n in range(N):
                antenna_rows.append(dict(snr_mode=mode, channel=profile, snr_db=config.REFERENCE_SNR_DB, antenna=n + config.FIRST_ANTENNA_LABEL, ber=float(errors[:, si, n].sum() / (config.BITS_PER_SYMBOL * dims[n] * F)), ser=float(symbol_errors[:, si, n].sum() / (dims[n] * F))))
    return (rows, antenna_rows, raw)

