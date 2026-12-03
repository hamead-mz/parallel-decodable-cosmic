"""S08: key-block and training-setting controls (bootstrap 95 % CI of raw-energy reduction)."""
import config
import matplotlib.pyplot as plt
from common import ci
from plot_utils import figure


def plot(data, out, P):
    col = config.COL['designed']
    for side in config.SIDE_VALUES:
        key_results, setting_results = data[side]['key_results'], data[side]['setting_results']
        fig, axes = plt.subplots(*config.PLOT_LAYOUTS['controls'], figsize=config.FIGSIZE['controls'])
        for key, vals in enumerate(key_results):
            mean, lo, hi = ci(vals)
            axes[0].errorbar(key, mean, yerr=[[mean - lo], [hi - mean]], fmt=config.PLOT_MARKER,
                             capsize=config.PLOT_CAPSIZE, color=col)
            print(f'key={key}, side={side}: reduction={mean:.3f}%, CI95=[{lo:.3f},{hi:.3f}]')
        for j, (label, vals) in enumerate(setting_results):
            mean, lo, hi = ci(vals)
            axes[1].errorbar(mean, j, xerr=[[mean - lo], [hi - mean]], fmt=config.PLOT_MARKER,
                             capsize=config.PLOT_CAPSIZE, color=col)
        axes[0].set(xlabel='Key block', ylabel='Raw-energy reduction (%)',
                    xticks=P['controls']['keys'], title=config.SIDE_LABEL[side])
        axes[1].set(yticks=range(len(setting_results)), yticklabels=[r[0] for r in setting_results],
                    xlabel='Raw-energy reduction (%)')
        axes[1].invert_yaxis(); axes[1].axvline(config.PLOT_ORIGIN, color=config.PLOT_REFERENCE_COLOR,
                                                ls=config.PLOT_ZERO_SHIFT_LINESTYLE)
        figure(out, f'S08_controls_c{side}', fig)
