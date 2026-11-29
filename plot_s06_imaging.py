"""S06 (image maps per side) and S10 (noise / weak-target sensitivity)."""
import config
import numpy as np
import matplotlib.pyplot as plt
from plot_utils import figure


def plot(data, out, P):
    for side in (1, 2):
        fig, axes = plt.subplots(1, 3, figsize=config.FIGSIZE['imaging_maps'], layout='constrained')
        for ax, method in zip(axes, config.COL):
            db = 20 * np.log10(np.maximum(abs(data['maps'][side, method]) / data['amp'], 1e-12))
            im = ax.imshow(db, origin='lower', extent=data['extent'], vmin=config.IMAGING_DB_RANGE[0],
                           vmax=config.IMAGING_DB_RANGE[1], cmap=config.IMAGING_CMAP, aspect='auto')
            ax.scatter([0, 1], [50, 51], facecolors='none', edgecolors='white', s=25)
            ax.set(title=f'{config.LABEL[method]} | {side}L', xlabel='Cross-range (m)', ylabel='Range (m)')
        fig.colorbar(im, ax=list(axes), label='Common-reference amplitude (dB)', shrink=.8)
        figure(out, f'S06_imaging_c{side}', fig, tight=False)
    noise, weak = data['noise'], data['weak']
    pairs = lambda axes: ((axes[0], noise, 'raw_snr_db', 'mimo_image_error_db'),
                          (axes[1], weak, 'weak_rcs_db', 'weak_peak_to_background_db'))
    fig, axes = plt.subplots(1, 2, figsize=config.FIGSIZE['imaging_sens'])
    for side, ls in ((1, '-'), (2, '--')):
        for method in config.COL:
            for ax, df, x, y in pairs(axes):
                q = df[(df.sides == side) & (df.method == method)].groupby(x)[y].mean()
                ax.plot(q.index, q, ls, marker='o', ms=3, color=config.COL[method],
                        label=f'{config.LABEL[method]} | {side}L')
    axes[0].set(xlabel='Raw-echo SNR (dB)', ylabel='MIMO image-error diagnostic (dB)', title='Common raw-echo noise')
    axes[1].set(xlabel='Weak-target RCS relative to strong (dB)', ylabel='Local peak / background RMS (dB)',
                title='Weak-target sweep, noiseless')
    for ax, df, x, y in pairs(axes):
        q = df[df.method == 'zero_shift'].groupby(x)[y].mean()
        ax.plot(q.index, q, ':', color=config.ZERO_SHIFT_COLOR, marker='x', ms=3, label='Common zero-shift')
    for ax in axes:
        ax.legend(fontsize=config.LEGEND_FS_SMALL); ax.grid(alpha=config.GRID_ALPHA)
    figure(out, 'S10_imaging_sensitivity', fig)
