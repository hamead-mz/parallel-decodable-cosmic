"""S07: BER and symbol-success throughput vs total-power block SNR, per side (S07_c1, S07_c2)."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, pipeline_tables, native_series


def plot(data, out, P):
    for side in config.SIDE_VALUES:
        fig, axes = plt.subplots(*config.PLOT_LAYOUTS['grid2'], figsize=config.FIGSIZE['grid2'])
        for row, ch in enumerate(config.PLOT_CHANNELS):
            for col, metric in enumerate(('ber', 'goodput')):
                ax = axes[row, col]
                native_drawn = False
                for pipeline, tables in pipeline_tables(data, 'curves'):
                    central = by_geom(tables, P['central'])
                    q = central[(central.sides == side) & (central.channel == ch) &
                                (central.snr_mode == 'total_received_snr')]
                    assert q.snr_db.max() <= config.MAX_PLOT_SNR_DB
                    candidate = config.PIPELINE_METHOD[pipeline]
                    z = q[q.method == candidate].groupby('snr_db')[metric].mean().sort_index()
                    if len(z):
                        ax.plot(z.index, z, label=config.PIPELINE_LABEL[pipeline],
                                **config.PIPELINE_STYLES[pipeline])
                    if not native_drawn:
                        native_drawn = native_series(ax, q, metric)
                ax.set(xlabel='Total-power block SNR (dB)',
                       ylabel='BER' if col == 0 else 'Symbol-success throughput (bit/sample)',
                       title=f'{config.SIDE_LABEL[side]} | {ch}', xticks=config.COMMUNICATION_SNR,
                       xlim=(min(config.COMMUNICATION_SNR)-config.PLOT_SNR_MARGIN_DB,
                             max(config.COMMUNICATION_SNR)+config.PLOT_SNR_MARGIN_DB))
                if col == 0: ax.set_yscale('log')
                ax.legend(fontsize=config.LEGEND_FS)
        figure(out, f'S07_communication_c{side}_to_{config.MAX_PLOT_SNR_DB:g}dB', fig)
