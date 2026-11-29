"""Actual bit/symbol error counting and Gaussian-reference weighted SE."""
import numpy as np
from .cosmic_2l_core import qam16_demodulate
from .ensemble_core import cosmic_receive
SNR=(-5.,0.,5.,10.,15.)
MODES=('ebn0','total_received_snr')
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
        variance = np.asarray([1 / (4 * 10 ** (s / 10)) if mode == 'ebn0' else N * c.energy_per_antenna / c.K / 10 ** (s / 10) for s in SNR])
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
                    diff = qam16_demodulate(estimates.reshape(-1)).reshape(F, len(SNR), d, 4) != truth[n][:, None, :, :]
                    errors[:, :, n] = np.count_nonzero(diff, axis=(2, 3))
                    symbol_errors[:, :, n] = np.count_nonzero(np.any(diff, axis=-1), axis=2)
            raw[f'{mode}_{profile}_bit_errors'] = errors
            raw[f'{mode}_{profile}_symbol_errors'] = symbol_errors
            beta = c.key_dimension / c.K
            Pn = c.energy_per_antenna / c.K
            bound = beta * np.sum(np.log2(1 + abs(h[:, None, :]) ** 2 * Pn / (beta * variance[None, :, None])), axis=-1)
            for prefix in sorted(set([min(16, F), min(32, F), F])):
                for si, snr in enumerate(SNR):
                    badbits = int(errors[:prefix, si].sum())
                    badsymbols = int(symbol_errors[:prefix, si].sum())
                    successes = total_symbols - symbol_errors[:prefix, si].sum(axis=-1)
                    rows.append(dict(snr_mode=mode, channel=profile, snr_db=snr, frames=prefix, bit_errors=badbits, total_bits=prefix * 4 * total_symbols, symbol_errors=badsymbols, total_symbols=prefix * total_symbols, ber=badbits / (prefix * 4 * total_symbols), ser=badsymbols / (prefix * total_symbols), goodput=4 * np.mean(successes) / c.K, effective_se=float(np.mean(bound[:prefix, si] * successes / (N * c.key_dimension))), raw_rate=4 * total_symbols / c.K))
            si = SNR.index(10.0)
            for n in range(N):
                antenna_rows.append(dict(snr_mode=mode, channel=profile, snr_db=10.0, antenna=n + 1, ber=float(errors[:, si, n].sum() / (4 * dims[n] * F)), ser=float(symbol_errors[:, si, n].sum() / (dims[n] * F))))
    return (rows, antenna_rows, raw)

