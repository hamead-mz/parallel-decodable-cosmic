"""S06 (image maps per side) and S10 (noise / weak-target sensitivity)."""
import config
import numpy as np
import matplotlib.pyplot as plt
from constants import DB_AMPLITUDE_FACTOR
from plot_utils import figure


def plot(data, out, P):
    for side in config.SIDE_VALUES:
        fig, axes = plt.subplots(*config.PLOT_LAYOUTS['imaging_maps'], figsize=config.FIGSIZE['imaging_maps'], layout='constrained')
        methods = [('cosmic', config.LABEL['cosmic'])] + [
            (config.PIPELINE_METHOD[p], config.PIPELINE_LABEL[p]) for p in config.PLOT_PIPELINES]
        for ax, (method, label) in zip(axes, methods):
            db = DB_AMPLITUDE_FACTOR * np.log10(np.maximum(abs(data['maps'][side, method]) / data['amp'], config.PLOT_IMAGING_DB_FLOOR))
            im = ax.imshow(db, origin='lower', extent=data['extent'], vmin=config.IMAGING_DB_RANGE[0],
                           vmax=config.IMAGING_DB_RANGE[1], cmap=config.IMAGING_CMAP, aspect='auto')
            ax.scatter(config.PLOT_MAP_TARGET_X, config.PLOT_MAP_TARGET_Y,
                       facecolors='none', edgecolors=config.PLOT_TARGET_EDGE_COLOR,
                       s=config.PLOT_MARKER_SIZE)
            ax.set(title=f'{label} | {config.SIDE_LABEL[side]}', xlabel='Cross-range (m)', ylabel='Range (m)')
        fig.colorbar(im, ax=list(axes), label='Common-reference amplitude (dB)',
                     shrink=config.PLOT_COLORBAR_SHRINK)
        figure(out, f'S06_imaging_c{side}', fig, tight=False)
    noise, weak = data['noise'], data['weak']
    pairs = lambda axes: ((axes[0], noise, 'raw_snr_db', 'mimo_image_error_db'),
                          (axes[1], weak, 'weak_rcs_db', 'weak_peak_to_background_db'))
    fig, axes = plt.subplots(*config.PLOT_LAYOUTS['imaging_sens'], figsize=config.FIGSIZE['imaging_sens'])
    for side in config.SIDE_VALUES:
        for ax, df, x, y in pairs(axes):
            q = df[(df.sides == side) & (df.method == 'cosmic')].groupby(x)[y].mean()
            ax.plot(q.index, q, color=config.PLOT_NATIVE_COLOR,
                    linestyle=config.PLOT_NATIVE_LINESTYLE, linewidth=config.PLOT_LINEWIDTH,
                    marker=config.PLOT_SIDE_MARKERS[side], label=f'{config.LABEL["cosmic"]} | {config.SIDE_LABEL[side]}')
        for pipeline in config.PLOT_PIPELINES:
            method = config.PIPELINE_METHOD[pipeline]
            for ax, df, x, y in pairs(axes):
                q = df[(df.sides == side) & (df.method == method)].groupby(x)[y].mean()
                style = dict(config.PIPELINE_STYLES[pipeline], marker=config.PLOT_SIDE_MARKERS[side])
                ax.plot(q.index, q, label=f'{config.PIPELINE_LABEL[pipeline]} | {config.SIDE_LABEL[side]}',
                        **style)
    axes[0].set(xlabel='Raw-echo SNR (dB)', ylabel='MIMO image-error diagnostic (dB)', title='Common raw-echo noise')
    axes[1].set(xlabel='Weak-target RCS relative to strong (dB)', ylabel='Local peak / background RMS (dB)',
                title='Weak-target sweep, noiseless')
    for ax, df, x, y in pairs(axes):
        q = df[df.method == 'zero_shift'].groupby(x)[y].mean()
        ax.plot(q.index, q, config.PLOT_ZERO_SHIFT_LINESTYLE,
                color=config.ZERO_SHIFT_COLOR, marker=config.PLOT_REFERENCE_MARKER,
                ms=config.PLOT_MARKERSIZE, label='Common zero-shift')
    for ax in axes:
        ax.legend(fontsize=config.LEGEND_FS_SMALL); ax.grid(alpha=config.GRID_ALPHA)
    figure(out, 'S10_imaging_sensitivity', fig)
