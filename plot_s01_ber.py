"""S01: BER vs reference Eb/N0 (first geometry), with native streams and 16-QAM AWGN theory."""
import config
import numpy as np
import matplotlib.pyplot as plt
from core.cosmic_2l_core import theoretical_ber_16qam
from common import by_geom
from plot_utils import figure, panel


def plot(data, out, P):
    first = by_geom(data['curves'], P['first']); streams = data['streams']
    fig, axes = plt.subplots(1, 2, figsize=config.FIGSIZE['wide'])
    for side, ax in zip((1, 2), axes):
        q = first[(first.sides == side) & (first.channel == 'equal') & (first.snr_mode == 'ebn0') & (first.snr_db <= 10)]
        panel(ax, q, 'ber')
        q = streams[(streams.sides == side) & (streams.snr_db <= 10)]
        for n in (1, 2):
            z = q[q.antenna == n].groupby('snr_db').ber.mean()
            ax.plot(z.index, z, ':', label=f'Native stream {n}')
        x = np.linspace(-5, 10, 100); ax.plot(x, theoretical_ber_16qam(x), 'k-.', label='16-QAM AWGN')
        ax.set(yscale='log', xlabel='Reference Eb/N0 (dB)', ylabel='BER', title='L' if side == 1 else '2L')
        ax.legend(fontsize=config.LEGEND_FS)
    figure(out, 'S01_BER', fig)
