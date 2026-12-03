"""S01: BER vs reference Eb/N0 (first geometry), with native streams and 16-QAM AWGN theory."""
import config
import numpy as np
import matplotlib.pyplot as plt
from core.cosmic_2l_core import theoretical_ber_16qam
from common import by_geom
from plot_utils import figure, pipeline_tables, native_series


def plot(data, out, P):
    streams = data['streams']
    fig, axes = plt.subplots(*config.PLOT_LAYOUTS['wide'], figsize=config.FIGSIZE['wide'])
    for side, ax in zip(config.SIDE_VALUES, axes):
        native_drawn = False
        for pipeline, tables in pipeline_tables(data, 'curves'):
            first = by_geom(tables, P['first'])
            q = first[(first.sides == side) & (first.channel == 'equal') &
                      (first.snr_mode == 'ebn0') & (first.snr_db <= config.BER_PLOT_MAX_DB)]
            candidate = config.PIPELINE_METHOD[pipeline]
            z = q[q.method == candidate].groupby('snr_db').ber.mean().sort_index()
            if len(z):
                ax.plot(z.index, z, label=config.PIPELINE_LABEL[pipeline],
                        **config.PIPELINE_STYLES[pipeline])
            if not native_drawn:
                native_drawn = native_series(ax, q, 'ber')
        q = streams[(streams.sides == side) & (streams.snr_db <= config.BER_PLOT_MAX_DB)]
        for n in config.STREAM_INDICES:
            z = q[q.antenna == n].groupby('snr_db').ber.mean()
            ax.plot(z.index, z, config.PLOT_STREAM_LINESTYLE, label=f'Native stream {n}')
        x = np.linspace(config.BER_PLOT_MIN_DB, config.BER_PLOT_MAX_DB, config.BER_PLOT_SAMPLES)
        ax.plot(x, theoretical_ber_16qam(x), color=config.PLOT_THEORY_COLOR,
                linestyle=config.PLOT_THEORY_LINESTYLE,
                label=f'{config.MODULATION_ORDER}-QAM AWGN')
        ax.set(yscale='log', xlabel='Reference Eb/N0 (dB)', ylabel='BER', title=config.SIDE_LABEL[side])
        ax.legend(fontsize=config.LEGEND_FS)
    figure(out, 'S01_BER', fig)
