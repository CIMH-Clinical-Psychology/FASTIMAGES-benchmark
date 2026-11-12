#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

Plotting for the SODA false alarm analysis on the 3T resting state
(6b_soda_FA_analysis.py). Loads the results of all n_samples jobs and produces:
  - per-interval contour plots of the false alarm rate per method, one row per
    period (fwd, bkw, any; or combined)
  - false alarm rate as a function of trials for fixed sample sizes per method
  - side-by-side comparison of the methods at the largest sample size

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import numpy as np
import pandas as pd
import joblib
import settings
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from scipy.stats import binom
from meg_utils.plotting import savefig
from mne_bids import BIDSPath
from glob import glob

intervals = settings.intervals_3T
alpha = 0.05
sns.set_context('paper', font_scale=1.5)

bids_base = BIDSPath(
    root=settings.bids_dir_3T + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# method in the results file -> name in the plots
methods = {'cluster':        'cluster permutation',
           'signflip':       'signflip permutation',
           'ttest':          't-test per period',
           'ttest_combined': 't-test combined'}

# shared plotting style
fa_levels  = [0.1, 0.2, 0.5]
contour_colors = ['#fdae61', '#d62728', '#8b0000']
contour_widths = [1, 3, 1]


# ── loader ────────────────────────────────────────────────────────────────────

def _load_falsealarm():
    """Load pkl.gz results split by n_samples."""
    template = bids_base.copy().update(processing='soda',
                                        suffix='falsealarm',
                                        task='NSAMPLES',
                                        extension='.pkl.gz')
    pattern = str(template.fpath).replace('task-NSAMPLES', 'task-*')
    files = sorted(glob(pattern))
    assert files, f'No results found, did 6b_soda_FA_analysis.py run? {pattern}'
    dfs = [joblib.load(f) for f in files]
    n_draws = {df.attrs['n_draws'] for df in dfs}
    assert len(n_draws) == 1, f'results with different {n_draws=}'
    df = pd.concat(dfs, ignore_index=True)
    df.attrs['n_draws'] = n_draws.pop()
    df['method_name'] = df.method.map(methods)
    return df


def _alpha_band(n_draws):
    """range in which 95% of the estimated false alarm rates fall if the true rate is alpha"""
    return binom.ppf([0.025, 0.975], n_draws, alpha) / n_draws


def _main_period(df):
    """one false alarm rate per method: either period, or the combined metric"""
    return df[df.period.isin(['any', 'combined'])]


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_per_interval(df_fa, method_name, savepath):
    """contour plot of the false alarm rate, one column per speed condition, one row per period."""
    periods = [p for p in ['fwd', 'bkw', 'any', 'combined'] if p in df_fa.period.unique()]
    # the uncorrected t-tests may have much higher rates than the others
    vmax = 0.3 if df_fa.falsealarm.max() <= 0.3 else 1
    fig, axs = plt.subplots(len(periods), len(intervals),
                            figsize=[3.5 * len(intervals), 3.25 * len(periods)],
                            squeeze=False)
    cf = None
    for j, period in enumerate(periods):
        for i, interval in enumerate(intervals):
            ax = axs[j, i]
            df_sel = df_fa[(df_fa.interval == interval) & (df_fa.period == period)]
            df_pivot = df_sel.pivot_table(index='n_trials', columns='n_samples',
                                          values='falsealarm', aggfunc='mean')
            X, Y = np.meshgrid(df_pivot.columns.values, df_pivot.index.values)
            Z = df_pivot.values
            cf = ax.contourf(X, Y, Z, levels=np.linspace(0, vmax, 13 if vmax < 1 else 11),
                             cmap='Blues', extend='max')
            for lvl, col, lw in zip(fa_levels, contour_colors, contour_widths):
                ax.contour(X, Y, Z, levels=[lvl], colors=[col], linewidths=lw)
            ax.set_xticks(np.arange(0, int(X.max()) + 5, 10))
            ax.set(xlabel='bootstrapped sample size' if j == len(periods) - 1 else '',
                   ylabel=f'{period}\ntrials per participant' if i == 0 else '')
            if j == 0:
                ax.set_title(f'{settings.format_interval(interval)} ms')

    fig.suptitle(f'SODA, {method_name}')
    plt.pause(0.1)
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    plt.pause(0.1)
    fig.subplots_adjust(right=0.9)
    legend_handles = [Line2D([], [], color=col, linewidth=lw, label=f'{int(lvl*100)}%')
                      for lvl, col, lw in zip(fa_levels, contour_colors, contour_widths)]
    fig.legend(handles=legend_handles, title='false alarms',
               loc='upper right', bbox_to_anchor=(0.995, 0.97), frameon=True)
    cax = fig.add_axes([0.92, 0.08, 0.012, 0.5])
    fig.colorbar(cf, cax=cax, label='false alarm rate')
    savefig(fig, savepath, tight=False)
    print(f'Saved {savepath}')


def plot_lines(df_fa, method_name, savepath, sample_sizes=[10, 20, 36]):
    """false alarm rate vs. trials for a few sample sizes, one panel per speed condition.

    The grey band is the range in which 95% of the estimated false alarm rates
    would fall if the true rate were exactly alpha (binomial, n_draws per cell).
    """
    lo, hi = _alpha_band(df_fa.attrs['n_draws'])
    df_sel = _main_period(df_fa)
    df_sel = df_sel[df_sel.n_samples.isin(sample_sizes)]
    palette = sns.color_palette('viridis', len(sample_sizes))

    fig, axs = plt.subplots(1, len(intervals), figsize=[3.5 * len(intervals), 3.75],
                            sharey=True)
    for i, interval in enumerate(intervals):
        ax = axs[i]
        ax.axhspan(lo, hi, color='gray', alpha=0.2, linewidth=0)
        ax.axhline(alpha, color='black', linestyle='--', alpha=0.5)
        sns.lineplot(df_sel[df_sel.interval == interval], x='n_trials', y='falsealarm',
                     hue='n_samples', palette=palette, ax=ax, legend=False)
        ax.set(xlabel='trials per participant',
               ylabel='false alarm rate' if i == 0 else '')
        ax.set_title(f'{settings.format_interval(interval)} ms')
    handles = [Line2D([], [], color=c, label=n) for c, n in zip(palette, sample_sizes)]
    fig.suptitle(f'SODA, {method_name} ({df_sel.period.iloc[0]})')
    # leave room for the legend on the right, savefig(tight=True) would crop it
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    fig.legend(handles=handles, title='sample size', loc='center left',
               bbox_to_anchor=(0.905, 0.5), frameon=True)
    savefig(fig, savepath, tight=False)
    print(f'Saved {savepath}')


def plot_comparison(df_fa, n_samples):
    """false alarm rate vs. trials of all methods at a fixed sample size."""
    df_sel = _main_period(df_fa)
    df_sel = df_sel[df_sel.n_samples == n_samples]
    lo, hi = _alpha_band(df_fa.attrs['n_draws'])
    hue_order = [methods[m] for m in methods if methods[m] in df_sel.method_name.unique()]
    palette = dict(zip(hue_order, sns.color_palette(n_colors=len(hue_order))))

    fig, axs = plt.subplots(1, len(intervals), figsize=[3.5 * len(intervals), 3.75],
                            sharey=True)
    for i, interval in enumerate(intervals):
        ax = axs[i]
        ax.axhspan(lo, hi, color='gray', alpha=0.2, linewidth=0)
        ax.axhline(alpha, color='black', linestyle='--', alpha=0.5)
        sns.lineplot(df_sel[df_sel.interval == interval], x='n_trials', y='falsealarm',
                     hue='method_name', hue_order=hue_order, palette=palette, ax=ax,
                     legend=False)
        ax.set(xlabel='trials per participant',
               ylabel='false alarm rate' if i == 0 else '')
        ax.set_title(f'{settings.format_interval(interval)} ms')
    handles = [Line2D([], [], color=palette[name], label=name) for name in hue_order]
    fig.suptitle(f'SODA false alarm rate with {n_samples} participants')
    # leave room for the legend on the right, savefig(tight=True) would crop it
    fig.tight_layout(rect=[0, 0, 0.85, 1])
    fig.legend(handles=handles, title='method', loc='center left',
               bbox_to_anchor=(0.855, 0.5), frameon=True)
    savepath = settings.plot_dir + '/figures/soda_falsealarm_methods_comparison.png'
    savefig(fig, savepath, tight=False)
    print(f'Saved {savepath}')


#%% ── main ──────────────────────────────────────────────────────────────────────

df_fa = _load_falsealarm()
missing = sorted(set(range(2, 37)) - set(df_fa.n_samples))
if missing:
    print(f'WARNING: no results yet for n_samples={missing}')

for method, method_name in methods.items():
    df_method = df_fa[df_fa.method == method]
    df_method.attrs = df_fa.attrs
    plot_per_interval(df_method, method_name,
                      settings.plot_dir + f'/figures/soda_falsealarm_contour_{method}.png')
    plot_lines(df_method, method_name,
               settings.plot_dir + f'/figures/soda_falsealarm_lines_{method}.png')

plot_comparison(df_fa, n_samples=df_fa.n_samples.max())
print('Done')
