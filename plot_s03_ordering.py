"""S03: per-antenna BER for weak-first / weak-last channel ordering."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, pipeline_tables, native_series


def plot(data, out, P):
    fig, axes = plt.subplots(*config.PLOT_LAYOUTS['grid2'], figsize=config.FIGSIZE['grid2'])
    for row, side in enumerate(config.SIDE_VALUES):
        for col, ch in enumerate(config.CHANNEL_ORDERING):
            ax = axes[row, col]
            native_drawn = False
            for pipeline, tables in pipeline_tables(data, 'antennas'):
                antennas = by_geom(tables, P['central'])
                q = antennas[(antennas.sides == side) & (antennas.channel == ch) &
                             (antennas.snr_mode == 'ebn0') &
                             (antennas.method == config.PIPELINE_METHOD[pipeline])]
                z = q.groupby('antenna').ber.mean().sort_index()
                if len(z):
                    ax.plot(z.index, z, label=config.PIPELINE_LABEL[pipeline],
                            **config.PIPELINE_STYLES[pipeline])
                if not native_drawn:
                    native_drawn = native_series(ax, q, 'ber', 'antenna')
            ax.set(yscale='log', xlabel='Antenna index', ylabel='BER', title=f'{config.SIDE_LABEL[side]} | {ch}')
            ax.legend(fontsize=config.LEGEND_FS)
    figure(out, 'S03_ordering', fig)
