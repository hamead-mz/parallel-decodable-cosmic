"""Data for S06/S10 (SAR imaging). Parallel unit: one (side, replicate) task."""
import config
from dataclasses import replace
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.fft import ifft
from common import operators_for, select_side, run_parallel
from core.cosmic_2l_core import build_keys, qam16_modulate, complex_normal
from core.ensemble_core import transmit
from core.protocol import PairedConfig, rng, bases_for, train_bases
from core.sar_imaging import (ImagingConfig, BackprojectionPlan, scene_transfer, spectra_of,
                              range_compress, image_metrics)

TARGETS = [config.STRONG_TARGET, (1., 51., config.WEAK_TARGET_AMP, 0.)]


def physical_waves(c, ops, keys, bases, frame, native, zero_shift=False):
    source = rng(config.SOURCE_RNG_TAG, frame).integers(
        0, 2, (config.IMAGING_ANTENNAS, config.IMAGING_KS, 4), dtype=np.int8)
    n_ant = config.IMAGING_ANTENNAS
    if zero_shift:
        waves = np.asarray([keys[n] @ qam16_modulate(source[n]) for n in range(n_ant)])
        return waves / np.sqrt(np.sum(abs(waves) ** 2, axis=1))[:, None]
    dims = c.cosmic_dimensions if native else c.parallel_dimensions
    data = [qam16_modulate(b[:r]) for b, r in zip(source, dims)]
    alpha, gamma, dd = transmit(c, ops, bases, data, native)
    assert max(d['constraint_residual'] for d in dd) < 1e-8
    return np.asarray([keys[n] @ (gamma[n] * alpha[n]) for n in range(n_ant)])


@lru_cache(maxsize=1)
def _scene(frames, grid_step):
    """Per-process cache: config, keys, operators, transfer functions, plan, reference energies."""
    c = PairedConfig('MIMO15_L6_D12', config.IMAGING_ANTENNAS, config.IMAGING_KS,
                     config.IMAGING_LAGS, config.IMAGING_DELTA, frames, (0.,), config.BASE_SEED,
                     waveform_length=config.IMAGING_WAVE_LENGTH, target_energy_per_antenna=1., sides=2)
    c.validate()
    cfg = replace(ImagingConfig(), grid_step=grid_step)
    keys = build_keys(c, rng(config.KEY_RNG_TAG, config.IMAGING_ANTENNAS, config.IMAGING_KS, 0))
    ops = operators_for(keys, config.IMAGING_LAGS)
    hs = scene_transfer(cfg, [config.STRONG_TARGET])
    hw = scene_transfer(cfg, [config.WEAK_TARGET_POS])
    plan = BackprojectionPlan(cfg)
    ref = []
    for f in range(frames):
        w = physical_waves(c, ops, keys, None, f, True)
        echo = np.einsum('mnf,nf->mf', hs, spectra_of(cfg, w), optimize=True)
        ref.append(float(np.mean(abs(ifft(echo, axis=-1)) ** 2)))
    return c, cfg, keys, ops, hs, hw, plan, ref


def _task(arg):
    p, side, rep = arg
    frames = p['frames']
    c, cfg, keys, full_ops, hs, hw, plan, reference = _scene(frames, p['grid_step'])
    c = replace(c, sides=side)
    ops = select_side(full_ops, side)
    print(f'imaging {side}L, start {rep}', flush=True)
    if side == 0: methods = {'zero_shift': None}
    elif rep < 0: methods = {'cosmic': None}
    else:
        initial = bases_for(c, rep)
        designed, _ = train_bases(c, ops, initial, p['samples'], p['steps'], rep, 0)
        methods = {'random': initial, 'designed': designed}
    noise_rows, weak_rows, maps, amp = [], [], {}, 0.
    for f in range(frames):
        noise = complex_normal(rng(config.NOISE_RNG_TAG, f), (config.IMAGING_ANTENNAS, cfg.nfft))
        for method, bases in methods.items():
            spectra = spectra_of(cfg, physical_waves(c, ops, keys, bases, f, method == 'cosmic',
                                                     zero_shift=method == 'zero_shift'))
            strong = plan.focus(range_compress(cfg, spectra, hs))
            weak = plan.focus(range_compress(cfg, spectra, hw))
            a_s = plan.focus(range_compress(cfg, spectra, hs, oracle=True))
            a_w = plan.focus(range_compress(cfg, spectra, hw, oracle=True))
            primary = strong + config.WEAK_TARGET_AMP * weak
            oracle = a_s + config.WEAK_TARGET_AMP * a_w
            if side != 0 and f == 0 and rep in (-1, 0):
                maps[side, method] = primary.copy()
                amp = max(amp, float(abs(oracle).max()))
            ni = plan.focus(range_compress(cfg, spectra, raw_noise=noise))
            for snr in config.RAW_ECHO_SNR:
                image = primary + np.sqrt(reference[f] / 10 ** (snr / 10)) * ni
                noise_rows.append(dict(sides=side, method=method, replicate=rep, frame=f, raw_snr_db=snr,
                                       **image_metrics(plan, image, oracle, TARGETS)))
            for rcs in config.WEAK_RCS:
                a = 10 ** (rcs / 20)
                weak_rows.append(dict(sides=side, method=method, replicate=rep, frame=f, weak_rcs_db=rcs,
                                      **image_metrics(plan, strong + a * weak, a_s + a * a_w, TARGETS)))
    return noise_rows, weak_rows, maps, amp


def compute(P, workers):
    p = P['imaging']
    tasks = [(p, 0, -2)] + [(p, s, r) for s in (1, 2) for r in p['starts']]
    res = run_parallel(_task, tasks, workers, 'imaging')
    noise, weak, maps, amp = [], [], {}, 0.
    for n, w, m, a in res:          # task order => deterministic merge
        noise += n; weak += w; maps.update(m); amp = max(amp, a)
    c, cfg, *_rest, plan, _ref = _scene(p['frames'], p['grid_step'])
    return dict(noise=pd.DataFrame(noise), weak=pd.DataFrame(weak), maps=maps, amp=amp,
                extent=[plan.x[0], plan.x[-1], plan.y[0], plan.y[-1]])
