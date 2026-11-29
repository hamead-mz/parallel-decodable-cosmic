"""S05: pilot study, one figure per side (S05_pilot_c1, S05_pilot_c2)."""
import config
import matplotlib.pyplot as plt
from plot_utils import figure


def plot(data, out, P):
    rows, frames = data['rows'], data['frames']
    for side in (1, 2):
        fig, axes = plt.subplots(1, 2, figsize=config.FIGSIZE['pilot'])
        for method in ('random', 'designed'):
            q = frames[(frames.sides == side) & (frames.method == method)].groupby('delta').auxiliary_energy.mean()
            axes[0].plot(q.index, q, 'o-', color=config.COL[method], label=config.LABEL[method])
            for ch, ls in (('equal', '-'), ('rayleigh_random', '--')):
                q = rows[(rows.sides == side) & (rows.method == method) & (rows.channel == ch) &
                         (rows.snr_mode == 'total_received_snr') & (rows.snr_db == 10)].groupby('delta').effective_se.mean()
                axes[1].plot(q.index, q, ls, marker='o', color=config.COL[method], label=f'{method} / {ch}')
        axes[0].set(yscale='log', xlabel='Delta', ylabel='Raw correction energy / frame', title=f'{side}L')
        axes[1].set(xlabel='Delta', ylabel='Error-weighted SE', title='10-dB total-power block SNR')
        for ax in axes:
            ax.legend(fontsize=config.LEGEND_FS); ax.grid(alpha=config.GRID_ALPHA)
        figure(out, f'S05_pilot_c{side}', fig)
