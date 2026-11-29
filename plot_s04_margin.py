"""S04: auxiliary-margin (Delta) trade-off at 10 dB."""
import config
import matplotlib.pyplot as plt
from plot_utils import figure


def plot(data, out, P):
    curves = data['curves']
    q = curves[(curves.N == P['central'][0]) & (curves.snr_db == 10)]
    COL = config.COL
    fig, axes = plt.subplots(2, 3, figsize=config.FIGSIZE['margin'])
    for row, side in enumerate((1, 2)):
        z = q[q.sides == side]
        for ch, ls in (('equal', '-'), ('rayleigh_random', '--')):
            for j, metric, mode in ((0, 'effective_se', 'total_received_snr'), (1, 'ber', 'ebn0')):
                a = z[(z.channel == ch) & (z.snr_mode == mode)].groupby(['delta', 'method'])[metric].mean().unstack()
                for method in ('random', 'designed'):
                    v = 100 * (a[method] / a.cosmic - 1) if j == 0 else 100 * (1 - a[method] / a.cosmic)
                    axes[row, j].plot(v.index, v, ls, marker='o', ms=3, color=COL[method], label=f'{method} / {ch}')
        a = z[(z.channel == 'equal') & (z.snr_mode == 'total_received_snr')].groupby(['delta', 'method']).raw_rate.mean().unstack()
        axes[row, 2].plot(a.index, 100 * a.designed / a.cosmic, 'o-', color=COL['designed'])
        axes[row, 2].plot(a.index, 100 * a.random / a.cosmic, 'o-', color=COL['random'])
        for j, y in enumerate(('SE gain vs Native (%)', 'BER reduction vs Native (%)', 'Raw-rate retention (%)')):
            axes[row, j].set(xlabel='Auxiliary margin Delta', ylabel=y, title=f'{side}L'); axes[row, j].grid(alpha=config.GRID_ALPHA)
            if j < 2: axes[row, j].legend(fontsize=6)
    figure(out, 'S04_margin_tradeoff', fig)
