"""Physical MIMO propagation, range compression, backprojection and image metrics."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import config
import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from constants import (SPEED_OF_LIGHT, PI, TWO_WAY_PROPAGATION_FACTOR,
                       WAVELENGTH_HALF_FACTOR, WAVELENGTH_QUARTER_FACTOR,
                       CENTERED_ARRAY_OFFSET, SQUARED_DISTANCE_EXPONENT,
                       DB_POWER_FACTOR, DB_AMPLITUDE_FACTOR)

C0 = SPEED_OF_LIGHT
@dataclass(frozen=True)
class ImagingConfig:
    n_tx: int = config.IMAGING_N_TX
    n_rx: int = config.IMAGING_N_RX
    fc: float = config.IMAGING_CARRIER_HZ
    bandwidth: float = config.IMAGING_BANDWIDTH_HZ
    pulse_seconds: float = config.IMAGING_PULSE_SECONDS
    key_dimension: int = config.IMAGING_KS
    nonzero_lags: int = config.IMAGING_LAGS
    delta: int = config.IMAGING_DELTA
    oversampling: int = config.IMAGING_OVERSAMPLING
    grid_step: float = config.PROFILES['full']['imaging']['grid_step']
    x_limits: tuple = config.IMAGING_X_LIMITS_M
    y_limits: tuple = config.IMAGING_Y_LIMITS_M

    @property
    def K(self):
        return int(round(self.bandwidth * self.pulse_seconds))

    @property
    def wavelength(self):
        return C0 / self.fc

    @property
    def range_cell(self):
        return C0 / (TWO_WAY_PROPAGATION_FACTOR * self.bandwidth)

    @property
    def nfft(self):
        return next_fast_len(TWO_WAY_PROPAGATION_FACTOR*self.K + int(np.ceil(
            TWO_WAY_PROPAGATION_FACTOR*max(self.y_limits)*self.bandwidth/C0)) +
            config.IMAGING_FFT_PADDING_SAMPLES)


def array_positions(cfg):
    spacing = cfg.wavelength / WAVELENGTH_HALF_FACTOR
    rx = (np.arange(cfg.n_rx) - (cfg.n_rx-CENTERED_ARRAY_OFFSET)/WAVELENGTH_HALF_FACTOR) * spacing
    tx = (np.arange(cfg.n_tx) - (cfg.n_tx-CENTERED_ARRAY_OFFSET)/WAVELENGTH_HALF_FACTOR) * cfg.n_rx * spacing
    phase_centers = ((tx[:, None] + rx[None, :]) / WAVELENGTH_HALF_FACTOR).ravel()
    np.testing.assert_allclose(np.diff(np.sort(phase_centers)), cfg.wavelength/WAVELENGTH_QUARTER_FACTOR,
                               atol=config.ARRAY_SPACING_TOLERANCE)
    return tx, rx, phase_centers


def spatial_grid(cfg):
    x = np.linspace(*cfg.x_limits, int(round((cfg.x_limits[1]-cfg.x_limits[0])/cfg.grid_step)) + config.GRID_ENDPOINT_INCLUSIVE)
    y = np.linspace(*cfg.y_limits, int(round((cfg.y_limits[1]-cfg.y_limits[0])/cfg.grid_step)) + config.GRID_ENDPOINT_INCLUSIVE)
    X, Y = np.meshgrid(x, y)
    return x, y, X, Y


def scene_transfer(cfg, targets):
    tx, rx, _ = array_positions(cfg)
    f = np.fft.fftfreq(cfg.nfft, config.UNIT_SCALE/cfg.bandwidth)
    H = np.zeros((cfg.n_rx, cfg.n_tx, cfg.nfft), complex)
    for x, y, re, im in targets:
        dtx = np.hypot(x-tx, y)
        drx = np.hypot(x-rx, y)
        atx = np.exp(-1j*TWO_WAY_PROPAGATION_FACTOR*PI*(cfg.fc+f)[None, :]*dtx[:, None]/C0) * (config.IMAGING_REFERENCE_DISTANCE_M/dtx[:, None])
        arx = np.exp(-1j*TWO_WAY_PROPAGATION_FACTOR*PI*(cfg.fc+f)[None, :]*drx[:, None]/C0) * (config.IMAGING_REFERENCE_DISTANCE_M/drx[:, None])
        H += complex(re, im) * arx[:, None, :] * atx[None, :, :]
    return H


def oversampled_ifft(spectrum, factor):
    if factor == config.UNIT_SCALE:
        return ifft(spectrum, axis=-1)
    n = spectrum.shape[-1]
    middle = (n+config.GRID_ENDPOINT_INCLUSIVE)//config.FFT_HALF_SPLIT_DIVISOR
    padded = np.zeros((*spectrum.shape[:-1], n*factor), complex)
    padded[..., :middle] = spectrum[..., :middle]
    padded[..., -(n-middle):] = spectrum[..., middle:]
    return factor * ifft(padded, axis=-1)


def range_compress(cfg, spectra, H=None, raw_noise=None, oracle=False, retain_samples=None):
    E = np.sum(np.abs(ifft(spectra, axis=-1))**config.SQUARED_MAGNITUDE_EXPONENT, axis=-1)
    if oracle:
        spectrum = H * np.abs(spectra)[None, :, :]**config.SQUARED_MAGNITUDE_EXPONENT / E[None, :, None]
    else:
        received = np.einsum('mnf,nf->mf', H, spectra, optimize=True) if H is not None else np.zeros((cfg.n_rx, cfg.nfft), complex)
        if raw_noise is not None:
            received += fft(raw_noise, axis=-1)
        spectrum = received[:, None, :] * spectra.conj()[None, :, :] / E[None, :, None]
    keep = retain_samples or int(np.ceil(config.IMAGING_KEEP_SAMPLE_OVERSAMPLING *
        (max(cfg.y_limits)+config.IMAGING_RANGE_MARGIN_M)*cfg.bandwidth/C0*cfg.oversampling)) + config.IMAGING_RECORD_PADDING_SAMPLES
    profiles = np.empty((cfg.n_rx, cfg.n_tx, keep), complex)
    for m in range(cfg.n_rx):
        profiles[m] = oversampled_ifft(spectrum[m], cfg.oversampling)[..., :keep]
    return profiles


class BackprojectionPlan:
    def __init__(self, cfg, x=None, y=None):
        self.cfg = cfg
        tx, rx, _ = array_positions(cfg)
        if x is None:
            x, y, X, Y = spatial_grid(cfg)
        else:
            X, Y = np.meshgrid(x, y)
        self.x, self.y, self.shape = x, y, X.shape
        X, Y = X.ravel(), Y.ravel()
        idx, fraction, phase, gain = [], [], [], []
        for rm in rx:
            drx = np.hypot(X-rm, Y)
            for tn in tx:
                dtx = np.hypot(X-tn, Y)
                tau = (dtx+drx)/C0
                q = tau*cfg.bandwidth*cfg.oversampling
                indices = np.floor(q).astype(np.int32)
                idx.append(indices); fraction.append(q-indices)
                phase.append(np.exp(1j*TWO_WAY_PROPAGATION_FACTOR*PI*cfg.fc*tau))
                gain.append((dtx*drx)/config.IMAGING_GAIN_NORMALIZATION)
        self.idx = np.asarray(idx)
        self.fraction = np.asarray(fraction)
        self.phase = np.asarray(phase)
        self.gain = np.asarray(gain)

    def focus(self, profiles):
        flat = profiles.reshape(-1, profiles.shape[-1])
        out = np.zeros(np.prod(self.shape), complex)
        for j, row in enumerate(flat):
            i = self.idx[j]; a = self.fraction[j]
            if i.min() < config.MINIMUM_POSITIVE_DIMENSION or i.max()+config.GRID_ENDPOINT_INCLUSIVE >= len(row):
                raise ValueError('Range-compressed record does not cover image grid.')
            v = (config.FIRST_INTERPOLATION_WEIGHT-a)*row[i] + a*row[i+config.GRID_ENDPOINT_INCLUSIVE]
            out += v*self.phase[j]*self.gain[j]
        return (out / len(flat)).reshape(self.shape)


def spectra_of(cfg, waves):
    return fft(waves, n=cfg.nfft, axis=-1)


def target_masks(plan, targets, azimuth_radius=config.IMAGING_TARGET_AZIMUTH_RADIUS_M,
                 range_radius=config.IMAGING_TARGET_RANGE_RADIUS_M):
    X, Y = np.meshgrid(plan.x, plan.y)
    mask = np.zeros(plan.shape, bool)
    for x, y, *_ in targets:
        mask |= ((X-x)/azimuth_radius)**SQUARED_DISTANCE_EXPONENT + ((Y-y)/range_radius)**SQUARED_DISTANCE_EXPONENT <= config.UNIT_ELLIPSE_BOUNDARY
    return mask


def image_metrics(plan, image, oracle, targets, weak=config.IMAGING_REFERENCE_WEAK):
    mask = target_masks(plan, targets)
    power = abs(image)**SQUARED_DISTANCE_EXPONENT
    signal = float(power[mask].sum()); background = float(power[~mask].sum())
    X, Y = np.meshgrid(plan.x, plan.y)
    weak_mask = ((X-weak[0])/config.IMAGING_WEAK_AZIMUTH_RADIUS_M)**SQUARED_DISTANCE_EXPONENT + ((Y-weak[1])/config.IMAGING_WEAK_RANGE_RADIUS_M)**SQUARED_DISTANCE_EXPONENT <= config.UNIT_ELLIPSE_BOUNDARY
    ring = (((X-weak[0])/config.IMAGING_RING_AZIMUTH_RADIUS_M)**SQUARED_DISTANCE_EXPONENT + ((Y-weak[1])/config.IMAGING_RING_RANGE_RADIUS_M)**SQUARED_DISTANCE_EXPONENT <= config.UNIT_ELLIPSE_BOUNDARY) & ~mask
    strong_only_mask = target_masks(plan, [config.IMAGING_STRONG_TARGET])
    weak_mask &= ~strong_only_mask
    peak = float(abs(image)[weak_mask].max()) if weak_mask.any() else np.nan
    rms = float(np.sqrt(power[ring].mean())) if ring.any() else np.nan
    result = dict(image_signal_to_background_db=float(DB_POWER_FACTOR*np.log10(max(signal,config.IMAGE_NUMERICAL_FLOOR)/max(background,config.IMAGE_NUMERICAL_FLOOR))),
        weak_peak_to_background_db=float(DB_AMPLITUDE_FACTOR*np.log10(max(peak,config.IMAGE_NUMERICAL_FLOOR)/max(rms,config.IMAGE_NUMERICAL_FLOOR))),
        weak_local_peak=peak, background_rms=rms,
        mimo_image_error_db=float(DB_POWER_FACTOR*np.log10(np.sum(abs(image-oracle)**SQUARED_DISTANCE_EXPONENT)/max(np.sum(abs(oracle)**SQUARED_DISTANCE_EXPONENT),config.IMAGE_NUMERICAL_FLOOR)))
    )
    if weak_mask.any():
        pos = np.argmax(np.where(weak_mask, abs(image), -np.inf))
        iy, ix = np.unravel_index(pos, plan.shape)
        result['weak_localization_error_m'] = float(np.hypot(plan.x[ix]-weak[0],plan.y[iy]-weak[1]))
    return result

