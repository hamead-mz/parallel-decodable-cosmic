"""S07: BER and symbol-success throughput vs total-power block SNR, per side (S07_c1, S07_c2)."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, panel


def plot(data, out, P):
    central = by_geom(data['curves'], P['central'])
    for side in (1, 2):
        fig, axes = plt.subplots(2, 2, figsize=config.FIGSIZE['grid2'])
        for row, ch in enumerate(('equal', 'rayleigh_random')):
            for col, metric in enumerate(('ber', 'goodput')):
                ax = axes[row, col]
                q = central[(central.sides == side) & (central.channel == ch) & (central.snr_mode == 'total_received_snr')]
                assert q.snr_db.max() <= 15
                panel(ax, q, metric)
                ax.set(xlabel='Total-power block SNR (dB)',
                       ylabel='BER' if col == 0 else 'Symbol-success throughput (bit/sample)',
                       title=f'{side}L | {ch}', xticks=config.COMMUNICATION_SNR, xlim=(-5.5, 15.5))
                if col == 0: ax.set_yscale('log')
                ax.legend(fontsize=config.LEGEND_FS)
        figure(out, f'S07_communication_c{side}_to_15dB', fig)
