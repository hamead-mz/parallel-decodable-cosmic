"""Physical MIMO propagation, range compression, backprojection and image metrics."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from scipy.fft import fft, ifft, next_fast_len
C0=299792458.
@dataclass(frozen=True)
class ImagingConfig:
    n_tx: int = 15
    n_rx: int = 15
    fc: float = 77e9
    bandwidth: float = 200e6
    pulse_seconds: float = 15e-6
    key_dimension: int = 200
    nonzero_lags: int = 6
    delta: int = 12
    oversampling: int = 8
    grid_step: float = .025
    x_limits: tuple = (-2., 2.)
    y_limits: tuple = (48., 52.)

    @property
    def K(self):
        return int(round(self.bandwidth * self.pulse_seconds))

    @property
    def wavelength(self):
        return C0 / self.fc

    @property
    def range_cell(self):
        return C0 / (2 * self.bandwidth)

    @property
    def nfft(self):
        return next_fast_len(2*self.K + int(np.ceil(2*max(self.y_limits)*self.bandwidth/C0)) + 64)


def array_positions(cfg):
    spacing = cfg.wavelength / 2
    rx = (np.arange(cfg.n_rx) - (cfg.n_rx-1)/2) * spacing
    tx = (np.arange(cfg.n_tx) - (cfg.n_tx-1)/2) * cfg.n_rx * spacing
    phase_centers = ((tx[:, None] + rx[None, :]) / 2).ravel()
    np.testing.assert_allclose(np.diff(np.sort(phase_centers)), cfg.wavelength/4, atol=1e-12)
    return tx, rx, phase_centers


def spatial_grid(cfg):
    x = np.linspace(*cfg.x_limits, int(round((cfg.x_limits[1]-cfg.x_limits[0])/cfg.grid_step))+1)
    y = np.linspace(*cfg.y_limits, int(round((cfg.y_limits[1]-cfg.y_limits[0])/cfg.grid_step))+1)
    X, Y = np.meshgrid(x, y)
    return x, y, X, Y


def scene_transfer(cfg, targets):
    tx, rx, _ = array_positions(cfg)
    f = np.fft.fftfreq(cfg.nfft, 1/cfg.bandwidth)
    H = np.zeros((cfg.n_rx, cfg.n_tx, cfg.nfft), complex)
    for x, y, re, im in targets:
        dtx = np.hypot(x-tx, y)
        drx = np.hypot(x-rx, y)
        atx = np.exp(-2j*np.pi*(cfg.fc+f)[None, :]*dtx[:, None]/C0) * (50/dtx[:, None])
        arx = np.exp(-2j*np.pi*(cfg.fc+f)[None, :]*drx[:, None]/C0) * (50/drx[:, None])
        H += complex(re, im) * arx[:, None, :] * atx[None, :, :]
    return H


def oversampled_ifft(spectrum, factor):
    if factor == 1:
        return ifft(spectrum, axis=-1)
    n = spectrum.shape[-1]
    middle = (n+1)//2
    padded = np.zeros((*spectrum.shape[:-1], n*factor), complex)
    padded[..., :middle] = spectrum[..., :middle]
    padded[..., -(n-middle):] = spectrum[..., middle:]
    return factor * ifft(padded, axis=-1)


def range_compress(cfg, spectra, H=None, raw_noise=None, oracle=False, retain_samples=None):
    E = np.sum(np.abs(ifft(spectra, axis=-1))**2, axis=-1)
    if oracle:
        spectrum = H * np.abs(spectra)[None, :, :]**2 / E[None, :, None]
    else:
        received = np.einsum('mnf,nf->mf', H, spectra, optimize=True) if H is not None else np.zeros((cfg.n_rx, cfg.nfft), complex)
        if raw_noise is not None:
            received += fft(raw_noise, axis=-1)
        spectrum = received[:, None, :] * spectra.conj()[None, :, :] / E[None, :, None]
    keep = retain_samples or int(np.ceil(2*(max(cfg.y_limits)+3)*cfg.bandwidth/C0*cfg.oversampling))+8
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
                phase.append(np.exp(2j*np.pi*cfg.fc*tau))
                gain.append((dtx*drx)/2500)
        self.idx = np.asarray(idx)
        self.fraction = np.asarray(fraction)
        self.phase = np.asarray(phase)
        self.gain = np.asarray(gain)

    def focus(self, profiles):
        flat = profiles.reshape(-1, profiles.shape[-1])
        out = np.zeros(np.prod(self.shape), complex)
        for j, row in enumerate(flat):
            i = self.idx[j]; a = self.fraction[j]
            if i.min() < 0 or i.max()+1 >= len(row):
                raise ValueError('Range-compressed record does not cover image grid.')
            v = (1-a)*row[i] + a*row[i+1]
            out += v*self.phase[j]*self.gain[j]
        return (out / len(flat)).reshape(self.shape)


def spectra_of(cfg, waves):
    return fft(waves, n=cfg.nfft, axis=-1)


def target_masks(plan, targets, azimuth_radius=.5, range_radius=.8):
    X, Y = np.meshgrid(plan.x, plan.y)
    mask = np.zeros(plan.shape, bool)
    for x, y, *_ in targets:
        mask |= ((X-x)/azimuth_radius)**2 + ((Y-y)/range_radius)**2 <= 1
    return mask


def image_metrics(plan, image, oracle, targets, weak=(1.,51.)):
    mask = target_masks(plan, targets)
    power = abs(image)**2
    signal = float(power[mask].sum()); background = float(power[~mask].sum())
    X, Y = np.meshgrid(plan.x, plan.y)
    weak_mask = ((X-weak[0])/.35)**2+((Y-weak[1])/.45)**2<=1
    ring = (((X-weak[0])/.9)**2+((Y-weak[1])/1.1)**2<=1) & ~mask
    strong_only_mask = target_masks(plan, [(0.,50.,1.,0.)])
    weak_mask &= ~strong_only_mask
    peak = float(abs(image)[weak_mask].max()) if weak_mask.any() else np.nan
    rms = float(np.sqrt(power[ring].mean())) if ring.any() else np.nan
    result = dict(image_signal_to_background_db=float(10*np.log10(max(signal,1e-30)/max(background,1e-30))),
        weak_peak_to_background_db=float(20*np.log10(max(peak,1e-30)/max(rms,1e-30))),
        weak_local_peak=peak, background_rms=rms,
        mimo_image_error_db=float(10*np.log10(np.sum(abs(image-oracle)**2)/max(np.sum(abs(oracle)**2),1e-30))))
    if weak_mask.any():
        pos = np.argmax(np.where(weak_mask, abs(image), -np.inf))
        iy, ix = np.unravel_index(pos, plan.shape)
        result['weak_localization_error_m'] = float(np.hypot(plan.x[ix]-weak[0],plan.y[iy]-weak[1]))
    return result

