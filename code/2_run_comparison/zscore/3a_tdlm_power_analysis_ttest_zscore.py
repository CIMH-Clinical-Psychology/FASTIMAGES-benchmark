#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Z-scored version of ../3a_tdlm_power_analysis_ttest.py: the same analysis, but the sequenceness
of each trial is z-scored across lags (as in the published version).
Result files get the suffix _zscore, plots are saved in plots/figures/zscored/
with the suffix _zscored.

Created on Tue Mar 17 12:07:28 2026

Create power contour plots as a function of trial numbers and sample size.

This script uses a simple ttest on the mean sequenceness values around
the expected time lag

Each draw also counts as a false positive (column `falsepos`) if a significant
result does not count towards the true positive: a run of consecutive lags with
significant positive sequenceness in t-tests per lag (uncorrected, p < 0.05,
t > 0) completely outside the expected lag +-10 ms.

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('../..'); sys.path.append('..')  # code/ and 2_run_comparison/
import argparse
import tdlm
import mne
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import make_seed, to_long_df
from mne_bids import BIDSPath
from mne.stats import permutation_t_test
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed


def has_false_positive(sig, window):
    """True if a run of consecutive significant lags lies completely outside the
    window that counts towards the true positive (expected lag +-10 ms).

    Parameters
    ----------
    sig : bool array [n_lags]
        Lags with significant positive sequenceness.
    window : set of int
        Lag indices of the expected lag +-10 ms.
    """
    run = []
    for i, s in enumerate(list(sig) + [False]):
        if s:
            run.append(i)
        elif run:
            if not window & set(run):
                return True
            run = []
    return False


def bootstrap(sf, window, n_trials, n_samples, n_draws=1000):
    """Bootstrap both participants and trials simultaneously.

    For each draw: sample n_samples participants (with replacement),
    then for each sampled participant sample n_trials trials (with replacement),
    t-test of the mean sequenceness within the window (expected lag +-10 ms).
    For the false positives, t-tests per lag (uncorrected).

    Parameters
    ----------
    sf : array [n_subj, n_trials_orig, n_lags]
        Trial-level sequenceness for one interval.
    window : list of int
        Lag indices of the expected lag +-10 ms.
    n_trials : int
        Number of trials to resample per participant.
    n_samples : int
        Number of participants to resample.
    n_draws : int
        Number of bootstrap repetitions.

    Returns
    -------
    ps : np.ndarray [n_draws]
        p-value of the t-test within the window for each draw.
    falsepos : np.ndarray [n_draws]
        Per-draw bool, run of significant lags (p < 0.05, t > 0) outside the window.
    """
    n_subj, n_trials_orig, n_features = sf.shape
    seed = make_seed(n_trials, n_samples)
    rng = np.random.default_rng(seed)

    # pre-draw all indices (the same draws as before 2026-11-23)
    subj_idx = rng.integers(0, n_subj, (n_draws, n_samples))
    trial_idx = rng.integers(0, n_trials_orig, (n_draws, n_samples, n_trials))

    window_set = set(window)
    ps, fps = [], []
    for draw in range(n_draws):
        # for each sampled participant, average over sampled trials -> mean sequenceness
        sf_sampled = sf[subj_idx[draw, :, None], trial_idx[draw]].mean(1)  # [n_samples, n_lags]
        # t-test of the mean sequenceness within the window
        _, p = ttest_1samp(sf_sampled[:, window].mean(1), 0)
        ps.append(p)
        # false positive: t-test per lag, run of significant positive lags outside the window
        t_lags, p_lags = ttest_1samp(sf_sampled, 0)
        fps.append(has_false_positive((p_lags < 0.05) & (t_lags > 0), window_set))
    return np.array(ps), np.array(fps)

#%% run bootstrap power analysis with ttest
from itertools import product
subjects = [f'sub-{i:02d}' for i in range(1, 31)]

bids_base = BIDSPath(
    root=settings.bids_dir_meg + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

pkl_seq = bids_base.copy().update(processing='trials', suffix='sequenceness_zscore',
                                  extension='.pkl.gz')
pkl_out = bids_base.copy().update(processing='ttest', suffix='powercontour_zscore',
                                   extension='.pkl.gz')

assert pkl_seq.fpath.is_file(), f'File not found, did 1a script run? {pkl_seq.fpath}'

max_trials = 64   # n_trials * 3
max_samples = 90  # n_subjects *3
n_draws = 1000

sf_trials = joblib.load(pkl_seq)['sf_trials']

pool = Parallel(-1)

n_trials = range(2, max_trials + 1)
n_samples = range(2, max_samples + 1)
df = pd.DataFrame()

#
params = list(product(n_trials, n_samples))

for iv in settings.intervals_MEG:
    sf = sf_trials[iv][:, :, 0, 1:]  # [n_subj, n_trials, n_lags], drop lag=0

    # expected lag +- 10 ms (lag 0 is dropped, so the index of a lag is lag - 1)
    lag_exp = settings.exp_lag[iv]
    window = list(range(lag_exp-2, lag_exp+1))

    results = pool(delayed(bootstrap)(sf, window, nt, ns, n_draws=n_draws)
                   for nt, ns in tqdm(params))
    # product iterates trials first, then samples -> reshape accordingly
    shape = [len(n_trials), len(n_samples), n_draws]
    ps = np.array([r[0] for r in results]).reshape(shape)
    fps = np.array([r[1] for r in results]).reshape(shape)
    power = (ps < 0.05).mean(-1)

    df_iv = to_long_df(power, value_name='power',
                       columns=['n_trials', 'n_samples'],
                       n_trials=n_trials, n_samples=n_samples)
    df_iv['falsepos'] = to_long_df(fps.mean(-1), value_name='falsepos',
                                   columns=['n_trials', 'n_samples'],
                                   n_trials=n_trials, n_samples=n_samples)['falsepos'].values
    df_iv['interval'] = iv

    df = pd.concat([df, df_iv])


joblib.dump(df, pkl_out.fpath)
#%% plotting
import matplotlib.pyplot as plt
from meg_utils.plotting import savefig
from matplotlib.lines import Line2D

df_power = joblib.load(pkl_out)
intervals = df_power.interval.unique()

fig, axs = plt.subplots(1, len(intervals), figsize=[4 * len(intervals), 4])

for i, interval in enumerate(intervals):
    ax = axs[i]
    df_sel = df_power[df_power.interval == interval]

    if len(df_sel) == 0:
        ax.set_title(f'{settings.format_interval(interval)} ms\n(no data)')
        continue

    # pivot to 2D grid for contour plot
    df_pivot = df_sel.pivot_table(index='n_trials', columns='n_samples',
                                  values='power', aggfunc='mean')
    X, Y = np.meshgrid(df_pivot.columns.values, df_pivot.index.values)
    Z = df_pivot.values

    cf = ax.contourf(X, Y, Z, levels=np.linspace(0, 1, 21), cmap='Blues')

    # contour lines at key power thresholds with graded colours
    power_levels = [0.5, 0.6, 0.7, 0.8, 0.9]
    contour_colors = ['#8b0000', '#f46d43', '#fdae61', '#d62728', '#fee08b']
    contour_widths = [1, 1, 1, 3, 1]
    for lvl, col, lw in zip(power_levels, contour_colors, contour_widths):
        ax.contour(X, Y, Z, levels=[lvl], colors=[col], linewidths=lw)

    ax.set_xticks(np.arange(0, 90, 10))
    ax.set(title=f'{settings.format_interval(interval)} ms',
           xlabel='bootstrapped sample size',
           ylabel='bootstrapped trials per participant' if i==0 else '')
    legend_handles = [Line2D([], [], color=col, linewidth=lw,
                             label=f'{int(lvl*100)}%')
                      for lvl, col, lw in zip(power_levels, contour_colors,
                                              contour_widths)]
    ax.legend(handles=legend_handles, title='power', loc='upper right',
              frameon=True)
fig.suptitle('Power contour: boostrapped participants × trials (ttest, z-scored)')

plt.pause(0.1)
fig.tight_layout(rect=[0, 0, 0.92, 1])
plt.pause(0.1)
fig.subplots_adjust(right=0.92)
cax = fig.add_axes([0.93, 0.175, 0.015, 0.6])
fig.colorbar(cf, cax=cax, label='power', shrink=0.5)
savefig(fig, settings.plot_dir + '/figures/zscored/power_contour_ttest_zscored.png', tight=False)

#%% mean across all speed conditions
df_mean = df_power.groupby(['n_trials', 'n_samples'])['power'].mean().reset_index()
df_pivot = df_mean.pivot_table(index='n_trials', columns='n_samples', values='power')
X, Y = np.meshgrid(df_pivot.columns.values, df_pivot.index.values)
Z = df_pivot.values

fig, ax = plt.subplots(1, 1, figsize=[8, 6])
cf = ax.contourf(X, Y, Z, levels=np.linspace(0, 1, 21), cmap='Blues')

power_levels = [0.5, 0.6, 0.7, 0.8, 0.9]
contour_colors = ['#8b0000', '#f46d43', '#fdae61', '#d62728', '#fee08b']
contour_widths = [1, 1, 1, 3, 1]
for lvl, col, lw in zip(power_levels, contour_colors, contour_widths):
    ax.contour(X, Y, Z, levels=[lvl], colors=[col], linewidths=lw)

ax.set_xticks(np.arange(0, 90, 10))
ax.set(title='',
       xlabel='bootstrapped sample size',
       ylabel='bootstrapped trials per participant')
legend_handles = [Line2D([], [], color=col, linewidth=lw, label=f'{int(lvl*100)}%')
                  for lvl, col, lw in zip(power_levels, contour_colors, contour_widths)]
ax.legend(handles=legend_handles, title='power', loc='upper right', frameon=True)
fig.suptitle('Power contour\nacross speed conditions (ttest, z-scored)')

# plt.pause(0.1)
# fig.tight_layout(rect=[0, 0, 0.92, 1])
# plt.pause(0.1)
fig.colorbar(cf, ax=ax,  label='power')
savefig(fig, settings.plot_dir + '/figures/zscored/power_contour_ttest_mean_zscored.png', tight=False)
