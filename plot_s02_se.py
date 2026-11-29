"""S02: error-weighted spectral efficiency vs total-power block SNR (up to 15 dB)."""
import config
import matplotlib.pyplot as plt
from common import by_geom
from plot_utils import figure, panel


def plot(data, out, P):
    central = by_geom(data['curves'], P['central'])
    fig, axes = plt.subplots(1, 2, figsize=config.FIGSIZE['wide'])
    for side, ax in zip((1, 2), axes):
        q = central[(central.sides == side) & (central.channel == 'equal') & (central.snr_mode == 'total_received_snr')]
        assert q.snr_db.max() <= 15
        panel(ax, q, 'effective_se')
        ax.set(xlabel='Total-power block SNR (dB)', ylabel='Error-weighted SE (bit/s/Hz)',
               title='L' if side == 1 else '2L', xticks=config.COMMUNICATION_SNR, xlim=(-5.5, 15.5))
        ax.legend(fontsize=config.LEGEND_FS)
    figure(out, 'S02_SE_to_15dB', fig)
