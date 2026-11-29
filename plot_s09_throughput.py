"""S09: natural-load throughput for two geometries."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure


def plot(data, out, P):
    curves = data['curves']
    fig, axes = plt.subplots(1, 2, figsize=config.FIGSIZE['wide'])
    for g, ax in zip(P['s09'], axes):
        q = by_geom(curves, g)
        q = q[(q.channel == 'equal') & (q.snr_mode == 'total_received_snr')]
        for side, ls in ((1, '-'), (2, '--')):
            for method in config.COL:
                z = q[(q.sides == side) & (q.method == method)].groupby('snr_db').goodput.mean()
                ax.plot(z.index, z, ls, marker='o', ms=3, color=config.COL[method],
                        label=f'{config.LABEL[method]} | {side}L')
        ax.set(xlabel='Total-power block SNR (dB)', ylabel='Symbol-success throughput (bit/sample)', title=f'N={g[0]}')
        ax.legend(fontsize=config.LEGEND_FS_TINY); ax.grid(alpha=config.GRID_ALPHA)
    figure(out, 'S09_natural_load_throughput', fig)
