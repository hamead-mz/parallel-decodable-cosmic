"""Matplotlib helpers shared by all plot_*.py files (imported only in the parent process)."""
import config  # noqa: F401
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def apply_style():
    matplotlib.rcParams.update(config.RCPARAMS)
    plt.rcParams.update(config.RCPARAMS_OVERRIDE)


FORMATS = list(config.PLOT_FORMATS)   # set by run.py from --formats


def set_formats(formats):
    FORMATS[:] = [f.lower().lstrip('.') for f in formats]


def figure(out, name, fig, tight=True):
    """Save one figure in every selected format (raster formats use FIG_DPI)."""
    if tight:
        fig.tight_layout()
    for ext in FORMATS:
        fig.savefig(out / f'{name}.{ext}', dpi=config.FIG_DPI, bbox_inches='tight')
    plt.close(fig)


def panel(ax, data, metric, x='snr_db'):
    for method in config.COL:
        q = data[data.method == method].groupby(x)[metric].mean().sort_index()
        if len(q):
            ax.plot(q.index, q, '--' if method == 'cosmic' else 'o-', ms=3,
                    color=config.COL[method], label=config.LABEL[method])
    ax.grid(alpha=config.GRID_ALPHA)
