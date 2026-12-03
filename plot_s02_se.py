"""S02: error-weighted spectral efficiency vs total-power block SNR (up to 15 dB)."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, pipeline_tables, native_series


def plot(data, out, P):
    fig, axes = plt.subplots(*config.PLOT_LAYOUTS['wide'], figsize=config.FIGSIZE['wide'])
    for side, ax in zip(config.SIDE_VALUES, axes):
        native_drawn = False
        for pipeline, tables in pipeline_tables(data, 'curves'):
            central = by_geom(tables, P['central'])
            q = central[(central.sides == side) & (central.channel == 'equal') &
                        (central.snr_mode == 'total_received_snr')]
            assert q.snr_db.max() <= config.MAX_PLOT_SNR_DB
            candidate = config.PIPELINE_METHOD[pipeline]
            z = q[q.method == candidate].groupby('snr_db').effective_se.mean().sort_index()
            if len(z):
                ax.plot(z.index, z, label=config.PIPELINE_LABEL[pipeline],
                        **config.PIPELINE_STYLES[pipeline])
            if not native_drawn:
                native_drawn = native_series(ax, q, 'effective_se')
        ax.set(xlabel='Total-power block SNR (dB)', ylabel='Error-weighted SE (bit/s/Hz)',
               title=config.SIDE_LABEL[side], xticks=config.COMMUNICATION_SNR,
               xlim=(min(config.COMMUNICATION_SNR)-config.PLOT_SNR_MARGIN_DB,
                     max(config.COMMUNICATION_SNR)+config.PLOT_SNR_MARGIN_DB))
        ax.legend(fontsize=config.LEGEND_FS)
    figure(out, f'S02_SE_to_{config.MAX_PLOT_SNR_DB:g}dB', fig)
