"""S04: auxiliary-margin (Delta) trade-off at 10 dB."""
import config
import matplotlib.pyplot as plt
from constants import PERCENT_CONVERSION_FACTOR
from plot_utils import figure, pipeline_tables


def plot(data, out, P):
    fig, axes = plt.subplots(*config.PLOT_LAYOUTS['margin'], figsize=config.FIGSIZE['margin'])
    for row, side in enumerate(config.SIDE_VALUES):
        for pipeline, tables in pipeline_tables(data, 'curves'):
            q = tables[(tables.N == P['central'][config.GEOMETRY_ZERO_INDEX]) &
                       (tables.snr_db == config.REFERENCE_SNR_DB) & (tables.sides == side)]
            candidate = config.PIPELINE_METHOD[pipeline]
            style = dict(config.PIPELINE_STYLES[pipeline])
            style.setdefault('markersize', config.PLOT_MARKERSIZE)
            for ch in config.MARGIN_CHANNELS:
                channel_style = dict(style, marker=config.PLOT_CHANNEL_MARKERS[ch])
                for j, metric, mode in ((0, 'effective_se', 'total_received_snr'), (1, 'ber', 'ebn0')):
                    a = q[(q.channel == ch) & (q.snr_mode == mode)].groupby(['delta', 'method'])[metric].mean().unstack()
                    if candidate not in a or 'cosmic' not in a:
                        continue
                    v = (PERCENT_CONVERSION_FACTOR * (a[candidate] / a.cosmic - config.RATIO_BASELINE) if j == 0
                         else PERCENT_CONVERSION_FACTOR * (config.RATIO_BASELINE - a[candidate] / a.cosmic))
                    axes[row, j].plot(v.index, v, label=f'{config.PIPELINE_LABEL[pipeline]} / {ch}', **channel_style)
            a = q[(q.channel == 'equal') & (q.snr_mode == 'total_received_snr')].groupby(['delta', 'method']).raw_rate.mean().unstack()
            if candidate in a and 'cosmic' in a:
                axes[row, 2].plot(a.index, PERCENT_CONVERSION_FACTOR * a[candidate] / a.cosmic,
                                  label=config.PIPELINE_LABEL[pipeline], **style)
        for j, y in enumerate(('SE gain vs Native (%)', 'BER reduction vs Native (%)', 'Raw-rate retention (%)')):
            axes[row, j].set(xlabel='Auxiliary margin Delta', ylabel=y, title=config.SIDE_LABEL[side]); axes[row, j].grid(alpha=config.GRID_ALPHA)
            if j < 3: axes[row, j].legend(fontsize=config.PLOT_LEGEND_FONTSIZE)
    figure(out, 'S04_margin_tradeoff', fig)
