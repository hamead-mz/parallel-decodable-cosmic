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
    """Save one figure in every selected format using the configured resolution."""
    if tight:
        fig.tight_layout()
    for ext in FORMATS:
        fig.savefig(out / f'{name}.{ext}', dpi=config.FIG_DPI, bbox_inches='tight')
    plt.close(fig)


def native_series(ax, frame, metric, x='snr_db'):
    """Draw the shared Native COSMIC reference once per axes."""
    q = frame[frame.method == 'cosmic'].groupby(x)[metric].mean().sort_index()
    if len(q):
        ax.plot(q.index, q, color=config.PLOT_NATIVE_COLOR,
                linestyle=config.PLOT_NATIVE_LINESTYLE,
                linewidth=config.PLOT_LINEWIDTH, label=config.LABEL['cosmic'])
        return True
    return False


def pipeline_tables(data, key):
    """Yield the selected pipeline result tables, with a legacy-data fallback."""
    for pipeline in config.PLOT_PIPELINES:
        nested = data.get(pipeline)
        if isinstance(nested, dict) and key in nested:
            yield pipeline, nested[key]
        elif key in data:
            yield pipeline, data[key]


