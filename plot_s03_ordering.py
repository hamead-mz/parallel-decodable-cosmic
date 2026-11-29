"""S03: per-antenna BER for weak-first / weak-last channel ordering."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, panel


def plot(data, out, P):
    antennas = by_geom(data['antennas'], P['central'])
    fig, axes = plt.subplots(2, 2, figsize=config.FIGSIZE['grid2'])
    for row, side in enumerate((1, 2)):
        for col, ch in enumerate(('fixed_weak_first', 'fixed_weak_last')):
            ax = axes[row, col]
            q = antennas[(antennas.sides == side) & (antennas.channel == ch) & (antennas.snr_mode == 'ebn0')]
            panel(ax, q, 'ber', 'antenna')
            ax.set(yscale='log', xlabel='Antenna index', ylabel='BER', title=f'{side}L | {ch}')
            ax.legend(fontsize=config.LEGEND_FS)
    figure(out, 'S03_ordering', fig)
