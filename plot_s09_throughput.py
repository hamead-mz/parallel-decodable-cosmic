"""S09: natural-load throughput for two geometries."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, pipeline_tables, native_series


def plot(data, out, P):
    fig, axes = plt.subplots(*config.PLOT_LAYOUTS['wide'], figsize=config.FIGSIZE['wide'])
    for g, ax in zip(P['s09'], axes):
        native_drawn = False
        for pipeline, tables in pipeline_tables(data, 'curves'):
            q = by_geom(tables, g)
            q = q[(q.channel == 'equal') & (q.snr_mode == 'total_received_snr')]
            for side in config.SIDE_VALUES:
                candidate = config.PIPELINE_METHOD[pipeline]
                z = q[(q.sides == side) & (q.method == candidate)].groupby('snr_db').goodput.mean()
                if len(z):
                    style = dict(config.PIPELINE_STYLES[pipeline], marker=config.PLOT_SIDE_MARKERS[side])
                    ax.plot(z.index, z, label=f'{config.PIPELINE_LABEL[pipeline]} | {config.SIDE_LABEL[side]}',
                            **style)
                if not native_drawn:
                    native = q[q.sides == side]
                    native_drawn = native_series(ax, native, 'goodput')
        ax.set(xlabel='Total-power block SNR (dB)', ylabel='Symbol-success throughput (bit/sample)', title=f'N={g[0]}')
        ax.legend(fontsize=config.LEGEND_FS_TINY); ax.grid(alpha=config.GRID_ALPHA)
    figure(out, 'S09_natural_load_throughput', fig)
