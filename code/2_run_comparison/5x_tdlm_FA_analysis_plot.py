#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 2026

Plotting for the TDLM false alarm analysis (5a_tdlm_FA_analysis_*.py).
Loads the results of all n_samples jobs of each method (cluster, signflip,
ttest, stateperm) and produces:
  - per-interval contour plots of the false alarm rate per method  (1×4)
  - false alarm rate as a function of trials for fixed sample sizes per method  (1×4)
  - side-by-side comparison of the methods at a fixed sample size  (1×4)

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

intervals = [32, 64, 128, 512]
alpha = 0.05
sns.set_context('paper', font_scale=1.5)

bids_base = BIDSPath(
    root=settings.bids_dir_meg + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# processing label of the results file -> name in the plots
methods = {'cluster':   'cluster permutation',
           'signflip':  'signflip permutation',
           'ttest':     'uncorrected t-test',
           'stateperm': 'state permutation (max)'}

# shared plotting style
fa_levels  = [0.1, 0.2, 0.5]
contour_colors = ['#fdae61', '#d62728', '#8b0000']
contour_widths = [1, 3, 1]


# ── loader ────────────────────────────────────────────────────────────────────

def _load_falsealarm(processing):
    """Load pkl.gz results split by n_samples, None if there are none."""
    template = bids_base.copy().update(processing=processing,
                                        suffix='falsealarm',
                                        task='NSAMPLES',
                                        extension='.pkl.gz')
    pattern = str(template.fpath).replace('task-NSAMPLES', 'task-*')
    files = sorted(glob(pattern))
    if not files:
        return None
    dfs = [joblib.load(f) for f in files]
    n_draws = {df.attrs['n_draws'] for df in dfs}
    assert len(n_draws) == 1, f'{processing}: results with different {n_draws=}'
    df = pd.concat(dfs, ignore_index=True)
    df.attrs['n_draws'] = n_draws.pop()
    df['method'] = methods[processing]
    return df


def _alpha_band(n_draws):
    """range in which 95% of the estimated false alarm rates fall if the true rate is alpha"""
    return binom.ppf([0.025, 0.975], n_draws, alpha) / n_draws


# ── plots ─────────────────────────────────────────────────────────────────────

def plot_per_interval(df_fa, method_name, savepath):
    """1×4 contour plot of the false alarm rate, one panel per speed condition."""
    # the uncorrected t-test has much higher rates than the others
    vmax = 0.3 if df_fa.falsealarm.max() <= 0.3 else 1
    fig, axs = plt.subplots(1, len(intervals), figsize=[4 * len(intervals), 3.75])
    cf = None
    for i, interval in enumerate(intervals):
        ax = axs[i]
        df_sel = df_fa[df_fa.interval == interval]
        if len(df_sel) == 0:
            ax.set_title(f'{settings.format_interval(interval)} ms\n(no data)')
            continue
        df_pivot = df_sel.pivot_table(index='n_trials', columns='n_samples',
                                      values='falsealarm', aggfunc='mean')
        X, Y = np.meshgrid(df_pivot.columns.values, df_pivot.index.values)
        Z = df_pivot.values
        cf = ax.contourf(X, Y, Z, levels=np.linspace(0, vmax, 13 if vmax < 1 else 11), cmap='Blues',
                         extend='max')
        for lvl, col, lw in zip(fa_levels, contour_colors, contour_widths):
            ax.contour(X, Y, Z, levels=[lvl], colors=[col], linewidths=lw)
        ax.set_xticks(np.arange(0, int(X.max()) + 5, 5))
        ax.set(xlabel='bootstrapped sample size',
               ylabel='trials per participant' if i == 0 else '')
        ax.set_title(f'{settings.format_interval(interval)} ms')

    axs[0].annotate('forward sequenceness',
                    xy=(0, 0.5), xycoords='axes fraction',
                    xytext=(-60, 0), textcoords='offset points',
                    va='center', ha='center', rotation=90,
                    fontsize=16)
    fig.suptitle(method_name)
    if cf is not None:
        plt.pause(0.1)
        fig.tight_layout(rect=[0, 0, 0.88, 1])
        plt.pause(0.1)
        fig.subplots_adjust(right=0.88)
        legend_handles = [Line2D([], [], color=col, linewidth=lw,
                                 label=f'{int(lvl*100)}%')
                          for lvl, col, lw in zip(fa_levels, contour_colors,
                                                  contour_widths)]
        fig.legend(handles=legend_handles, title='false alarms',
                   loc='upper right', bbox_to_anchor=(0.99, 0.97), frameon=True)
        cax = fig.add_axes([0.9, 0.08, 0.015, 0.5])
        fig.colorbar(cf, cax=cax, label='false alarm rate')
    savefig(fig, savepath, tight=False)
    print(f'Saved {savepath}')


def plot_lines(df_fa, method_name, savepath, sample_sizes=[10, 20, 30]):
    """1×4 false alarm rate vs. trials for a few sample sizes, one panel per speed condition.

    The grey band is the range in which 95% of the estimated false alarm rates
    would fall if the true rate were exactly alpha (binomial, n_draws per cell).
    """
    lo, hi = _alpha_band(df_fa.attrs['n_draws'])

    df_sel = df_fa[df_fa.n_samples.isin(sample_sizes)]
    palette = sns.color_palette('viridis', len(sample_sizes))

    fig, axs = plt.subplots(1, len(intervals), figsize=[4 * len(intervals), 3.75],
                            sharey=True)
    for i, interval in enumerate(intervals):
        ax = axs[i]
        ax.axhspan(lo, hi, color='gray', alpha=0.2, linewidth=0)
        ax.axhline(alpha, color='black', linestyle='--', alpha=0.5)
        sns.lineplot(df_sel[df_sel.interval == interval], x='n_trials', y='falsealarm',
                     hue='n_samples', palette=palette, ax=ax, legend=i == len(intervals) - 1)
        ax.set(xlabel='trials per participant',
               ylabel='false alarm rate' if i == 0 else '')
        ax.set_title(f'{settings.format_interval(interval)} ms')
    axs[-1].legend(title='sample size', frameon=True)
    fig.suptitle(method_name)
    savefig(fig, savepath)
    print(f'Saved {savepath}')


def plot_comparison(datasets, n_samples=30):
    """1×4 false alarm rate vs. trials of all methods at a fixed sample size."""
    df_all = pd.concat([df for _, df in datasets], ignore_index=True)
    df_sel = df_all[df_all.n_samples == n_samples]
    lo, hi = _alpha_band(min(df.attrs['n_draws'] for _, df in datasets))

    fig, axs = plt.subplots(1, len(intervals), figsize=[4 * len(intervals), 3.75],
                            sharey=True)
    for i, interval in enumerate(intervals):
        ax = axs[i]
        ax.axhspan(lo, hi, color='gray', alpha=0.2, linewidth=0)
        ax.axhline(alpha, color='black', linestyle='--', alpha=0.5)
        sns.lineplot(df_sel[df_sel.interval == interval], x='n_trials', y='falsealarm',
                     hue='method', hue_order=[name for name, _ in datasets], ax=ax,
                     legend=i == len(intervals) - 1)
        ax.set(xlabel='trials per participant',
               ylabel='false alarm rate' if i == 0 else '')
        ax.set_title(f'{settings.format_interval(interval)} ms')
    axs[-1].legend(title='method', frameon=True)
    fig.suptitle(f'False alarm rate with {n_samples} participants')
    savepath = settings.plot_dir + '/figures/tdlm_falsealarm_methods_comparison.png'
    savefig(fig, savepath)
    print(f'Saved {savepath}')


#%% ── main ──────────────────────────────────────────────────────────────────────

available = []
for processing, method_name in methods.items():
    df_fa = _load_falsealarm(processing)
    if df_fa is None:
        print(f'WARNING: no data found for "{method_name}", skipping')
        continue
    missing = sorted(set(range(2, 31)) - set(df_fa.n_samples))
    if missing:
        print(f'WARNING: {method_name}: no results yet for n_samples={missing}')
    available.append((method_name, df_fa))

    plot_per_interval(df_fa, method_name,
                      settings.plot_dir + f'/figures/tdlm_falsealarm_contour_{processing}.png')
    plot_lines(df_fa, method_name,
               settings.plot_dir + f'/figures/tdlm_falsealarm_lines_{processing}.png')

assert available, 'No results found for any method, did 5a_tdlm_FA_analysis_*.py run?'
plot_comparison(available)
print('Done')
