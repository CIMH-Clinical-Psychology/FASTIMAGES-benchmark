#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Z-scored version of ../3a_tdlm_power_analysis_plot.py: the same analysis, but the sequenceness
of each trial is z-scored across lags (as in the published version).
Result files get the suffix _zscore, plots are saved in plots/figures/zscored/
with the suffix _zscored.

Created on Thu Mar 20 2026

All power contour plotting for TDLM power analysis.
Loads results from all three statistical methods (signflip, ttest, cluster)
and produces:
  - per-interval contour plots for each method  (1×4)
  - mean-across-intervals contour plot per method  (1×1)
  - side-by-side comparison across methods  (1×3)

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('../..'); sys.path.append('..')  # code/ and 2_run_comparison/
import numpy as np
import pandas as pd
import joblib
import settings
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from meg_utils.plotting import savefig
from mne_bids import BIDSPath
from glob import glob

intervals = [32, 64, 128, 512]
sns.set_context('paper', font_scale=1.5)

bids_base = BIDSPath(
    root=settings.bids_dir_meg + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# shared plotting style, for the power and the false positive rate
styles = {
    'power': dict(label='power', cmap='Blues', levels=[0.5, 0.6, 0.7, 0.8, 0.9],
                  colors=['#8b0000', '#f46d43', '#fdae61', '#d62728', '#fee08b'],
                  widths=[1, 1, 1, 3, 1]),
    'falsepos': dict(label='false positive rate', cmap='Reds', levels=[0.05, 0.1, 0.2, 0.5],
                     colors=['#08306b', '#2171b5', '#6baed6', '#c6dbef'],
                     widths=[3, 1, 1, 1]),
}
# the sample of the study: participants and trials per speed condition
final_sample = {'n_samples': 30, 'n_trials': 16}


# ── loaders ───────────────────────────────────────────────────────────────────

def _load_pkl_method(processing):
    """Load pkl.gz results split by n_samples (signflip / cluster)."""
    template = bids_base.copy().update(processing=processing,
                                        suffix='powercontour_zscore',
                                        task='NSAMPLES',
                                        extension='.pkl.gz')
    pattern = str(template.fpath).replace('task-NSAMPLES', 'task-*')
    files = sorted(glob(pattern))
    assert files, f'{processing} : {pattern} not found'
    df = pd.concat([joblib.load(f) for f in files], ignore_index=True)
    df['method'] = processing
    return df


def _load_ttest():
    """Load ttest results (single CSV file)."""
    pkl_out = bids_base.copy().update(processing='ttest', suffix='powercontour_zscore',
                                       extension='.pkl.gz')
    if not pkl_out.fpath.is_file():
        return None
    df = joblib.load(pkl_out.fpath)
    df['method'] = 't-test'
    return df


# ── shared plot helpers ───────────────────────────────────────────────────────

def _contour_ax(ax, Z, X, Y, i=0, value='power'):
    """Draw filled contour + threshold lines on ax. Returns cf handle."""
    st = styles[value]
    cf = ax.contourf(X, Y, Z, levels=np.linspace(0, 1, 21), cmap=st['cmap'])
    for lvl, col, lw in zip(st['levels'], st['colors'], st['widths']):
        ax.contour(X, Y, Z, levels=[lvl], colors=[col], linewidths=lw)
    ax.set_xticks(np.arange(0, int(X.max()) + 10, 10))
    ax.set(xlabel='bootstrapped sample size',
           ylabel='trials per participant' if i == 0 else '')
    return cf


def _add_colorbar(fig, cf, axs, value='power'):
    st = styles[value]
    plt.pause(0.1)
    fig.tight_layout(rect=[0, 0, 0.92, 1])
    plt.pause(0.1)
    fig.subplots_adjust(right=0.92)
    # figure-level legend above colorbar
    legend_handles = [Line2D([], [], color=col, linewidth=lw, label=f'{lvl*100:g}%')
                      for lvl, col, lw in zip(st['levels'], st['colors'], st['widths'])]
    fig.legend(handles=legend_handles, title=st['label'],
               loc='upper right', bbox_to_anchor=(0.99, 0.97), frameon=True)
    cax = fig.add_axes([0.93, 0.08, 0.015, 0.5])
    fig.colorbar(cf, cax=cax, label=st['label'])


# ── per-method plots ──────────────────────────────────────────────────────────

def plot_per_interval(df_power, method_name, savepath, value='power'):
    """1×4 contour plot, one panel per speed condition."""
    fig, axs = plt.subplots(1, len(intervals), figsize=[4 * len(intervals), 3.75])
    cf = None
    for i, interval in enumerate(intervals):
        ax = axs[i]
        df_sel = df_power[df_power.interval == interval]
        if len(df_sel) == 0:
            ax.set_title(f'{settings.format_interval(interval)} ms\n(no data)')
            continue
        df_pivot = df_sel.pivot_table(index='n_trials', columns='n_samples',
                                      values=value, aggfunc='mean')
        X, Y = np.meshgrid(df_pivot.columns.values, df_pivot.index.values)
        Z = df_pivot.values
        cf = _contour_ax(ax, Z, X, Y, i, value)
        ax.set_title(f'{settings.format_interval(interval)} ms')
        ax.set_ylim([2, 60])
        ax.set_xlim([2, 80])

    axs[0].annotate('forward sequenceness',
                     xy=(0, 0.5), xycoords='axes fraction',
                     xytext=(-60, 0), textcoords='offset points',
                     va='center', ha='center', rotation=90,
                     fontsize=16)
    if cf is not None:
        _add_colorbar(fig, cf, axs, value)
    savefig(fig, savepath, tight=False)
    print(f'Saved {savepath}')


# ── comparison plot ───────────────────────────────────────────────────────────

def plot_comparison(datasets, savepath, value='power'):
    """1×N side-by-side contour of the mean across speed conditions, one panel per method."""
    n = len(datasets)
    fig, axs = plt.subplots(1, n, figsize=[6 * n, 5], sharey=True, sharex=True)
    if n == 1:
        axs = [axs]
    cf = None
    for i, (method_name, df_power) in enumerate(datasets):
        ax = axs[i]
        df_mean = df_power.groupby(['n_trials', 'n_samples'])[value].mean().reset_index()
        df_pivot = df_mean.pivot_table(index='n_trials', columns='n_samples',
                                        values=value)
        X, Y = np.meshgrid(df_pivot.columns.values, df_pivot.index.values)
        Z = df_pivot.values
        cf = _contour_ax(ax, Z, X, Y, i, value)
        ax.set_title(method_name)
    fig.suptitle(f'{styles[value]["label"].capitalize()} contour: mean across speed conditions (z-scored)')
    if cf is not None:
        _add_colorbar(fig, cf, axs, value)
    savefig(fig, savepath, tight=False)
    print(f'Saved {savepath}')


#%% ── main ──────────────────────────────────────────────────────────────────────

all_methods = [
    ('permutation t-test', _load_pkl_method('signflip')),
    ('ttest',              _load_ttest()),
    ('cluster',            _load_pkl_method('cluster')),
]

fnames = {
    'permutation t-test': 'signflip',
    'ttest':              'ttest',
    'cluster':            'cluster',
}

df_all = pd.concat([dfx[1] for dfx in all_methods])
plot_per_interval(df_all, 'mean', settings.plot_dir + f'/figures/zscored/tdlm_power_contours_mean_zscored.png')

available = []
for method_name, df in all_methods:
    if df is None:
        print(f'WARNING: no data found for "{method_name}", skipping')
        continue
    available.append((method_name, df))
    stem = fnames[method_name]
    plot_per_interval(df, method_name, settings.plot_dir + f'/figures/zscored/tdlm_power_contour_{stem}_zscored.png')
    # false positives: significant results that do not count towards the true positive
    plot_per_interval(df, method_name, settings.plot_dir + f'/figures/zscored/tdlm_falsepos_contour_{stem}_zscored.png',
                      value='falsepos')

assert len(available) == 3, 'No results found for any method'
plot_comparison(available, settings.plot_dir + '/figures/zscored/tdlm_power_contour_methods_comparison_zscored.png')
plot_comparison(available, settings.plot_dir + '/figures/zscored/tdlm_falsepos_contour_methods_comparison_zscored.png',
                value='falsepos')

# power and false positive rate for the sample of the study
df_final = pd.concat([df.assign(method=name) for name, df in available])
df_final = df_final[(df_final.n_samples == final_sample['n_samples']) &
                    (df_final.n_trials == final_sample['n_trials'])]
print(f"power and false positive rate with {final_sample['n_samples']} participants, "
      f"{final_sample['n_trials']} trials:")
print(df_final.pivot_table(index='method', columns='interval', values=['power', 'falsepos']).round(3))
print('Done')
