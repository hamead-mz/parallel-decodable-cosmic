"""S05: pilot study, one figure per side (S05_pilot_c1, S05_pilot_c2)."""
import config
import matplotlib.pyplot as plt
from plot_utils import figure


def plot(data, out, P):
    rows, frames = data['rows'], data['frames']
    for side in config.SIDE_VALUES:
        fig, axes = plt.subplots(*config.PLOT_LAYOUTS['pilot'], figsize=config.FIGSIZE['pilot'])
        for pipeline in config.PLOT_PIPELINES:
            method = config.PIPELINE_METHOD[pipeline]
            style = dict(config.PIPELINE_STYLES[pipeline])
            style.setdefault('markersize', config.PLOT_MARKERSIZE)
            q = frames[(frames.sides == side) & (frames.method == method)].groupby('delta').auxiliary_energy.mean()
            axes[0].plot(q.index, q, label=config.PIPELINE_LABEL[pipeline], **style)
            for ch in config.MARGIN_CHANNELS:
                q = rows[(rows.sides == side) & (rows.method == method) & (rows.channel == ch) &
                         (rows.snr_mode == 'total_received_snr') & (rows.snr_db == config.REFERENCE_SNR_DB)].groupby('delta').effective_se.mean()
                channel_style = dict(style, linestyle=config.PLOT_CHANNEL_LINESTYLES[ch])
                axes[1].plot(q.index, q, label=f'{config.PIPELINE_LABEL[pipeline]} / {ch}', **channel_style)
        axes[0].set(yscale='log', xlabel='Delta', ylabel='Raw correction energy / frame', title=config.SIDE_LABEL[side])
        axes[1].set(xlabel='Delta', ylabel='Error-weighted SE',
                    title=f'{config.REFERENCE_SNR_DB:g}-dB total-power block SNR')
        for ax in axes:
            ax.legend(fontsize=config.LEGEND_FS); ax.grid(alpha=config.GRID_ALPHA)
        figure(out, f'S05_pilot_c{side}', fig)
