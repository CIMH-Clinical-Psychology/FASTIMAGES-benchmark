#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Overview of the false positive rate of all tests on the resting state, for TDLM on
MEG and SODA on fMRI.

The script only collects the results of 5b_tdlm_FA_analysis.py and
6b_soda_FA_analysis.py, it computes nothing new. No sequence was shown in the
resting state, so every significant result is a false positive. Sample of the
study: TDLM 30 participants x 16 windows, SODA 36 participants (all with a
resting state) x 15 windows, 1000 draws of random windows, no bootstrap of
participants. All tests are one-sided: positive sequenceness (TDLM), positive
onset and negative offset slopes (SODA).

Until 2026-11-25 this script also showed the false positives in the bootstrap of the power analysis. They were removed,
because they depend on how well the expected window fits the data, not only
on the test.

Output:
    plots/figures/falsepos_overview.csv   all numbers (long format, with 95% CI)
    plots/figures/falsepos_overview.md    table test x speed condition
    plots/figures/falsepos_overview.png   grouped bar plot, TDLM left, SODA right, without the
                                          2148 ms condition and the state permutation test. The
                                          first (hatched) bar of each test is the mean over the
                                          4 speed conditions 132-612 ms.

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import seaborn as sns
import settings
from meg_utils.plotting import savefig
from mne_bids import BIDSPath

intervals = [32, 64, 128, 512, 2048]  # 2048: SODA only
alpha = 0.05
colors = dict(zip(intervals, settings.palette_wittkuhn2))

# tests per method, in the order of the figure and the table: (label of the table, label of the figure)
tests = {
    'TDLM': {'cluster': ('cluster permutation', 'cluster\npermutation'),
             'signflip': ('sign-flip permutation (max-t)', 'sign-flip\npermutation'),
             'ttest': ('t-test per lag (uncorrected)', 't-test\nper lag'),
             'stateperm': ('state permutation (max)', 'state\npermutation')},
    'SODA': {'cluster': ('cluster permutation', 'cluster\npermutation'),
             'signflip': ('sign-flip permutation (max-t)', 'sign-flip\npermutation'),
             'ttest': ('t-test per period (onset or offset)', 't-test\nper period'),
             'ttest_combined': ('t-test combined period', 't-test\ncombined')},
}
titles = {'TDLM': 'TDLM on the MEG resting state', 'SODA': 'SODA on the fMRI resting state'}
titles_short = {'TDLM': 'TDLM, MEG resting state', 'SODA': 'SODA, fMRI resting state'}  # figure

out_csv = settings.plot_dir + '/figures/falsepos_overview.csv'
out_md = settings.plot_dir + '/figures/falsepos_overview.md'
out_png = settings.plot_dir + '/figures/falsepos_overview.png'

bids_meg = BIDSPath(root=settings.bids_dir_meg + '/derivatives', datatype='results',
                    subject='group', task='main', check=False)
bids_3T = BIDSPath(root=settings.bids_dir_3T + '/derivatives', datatype='results',
                   subject='group', task='main', check=False)


#%% collect all numbers in one long table

fa_tdlm = joblib.load(bids_meg.copy().update(processing='tdlm', suffix='falsealarm',
                                             extension='.pkl.gz').fpath)
fa_soda = joblib.load(bids_3T.copy().update(processing='soda', suffix='falsealarm',
                                            extension='.pkl.gz').fpath)
# SODA: a false positive in either period, as in the plot of 6b
fa_soda = fa_soda[fa_soda.period.isin(['any', 'combined'])]

columns = ['method', 'interval', 'falsealarm', 'ci_low', 'ci_high', 'n_draws', 'n_samples', 'n_trials']
df_all = pd.concat([fa_tdlm[columns].assign(modality='TDLM'),
                    fa_soda[columns].assign(modality='SODA')], ignore_index=True)
df_all = df_all.rename(columns={'falsealarm': 'rate'})
df_all['interval'] = df_all.interval.astype(int)
df_all = df_all[['modality', 'method', 'interval', 'rate', 'ci_low', 'ci_high',
                 'n_draws', 'n_samples', 'n_trials']]
df_all.to_csv(out_csv, index=False)
print(f'Saved {out_csv}')


#%% table test x speed condition

def fmt(r):
    """rate in percent with the 95% CI"""
    return f'{r.rate:.1%} ({r.ci_low:.1%}-{r.ci_high:.1%})'.replace('%', '')


# the table follows Supplement Table 1 of the paper: the four speed conditions of both
# modalities (132-612 ms), without the 2148 ms condition (SODA only); the mean is over these four
table_intervals = [iv for iv in intervals if iv != 2048]
header = '| test | mean | ' + ' | '.join(f'{settings.format_interval(iv)} ms' for iv in table_intervals) + ' |'
lines = ['# False positive rate of all tests on the resting state', '',
         'Rate in % with the 95% Wilson confidence interval. Made by `9_false_positive_overview.py`.', '',
         header, '|---' * (len(table_intervals) + 2) + '|']
for modality, labels in tests.items():
    sel_mod = df_all[df_all.modality == modality]
    n_samples, n_trials, n_draws = sel_mod[['n_samples', 'n_trials', 'n_draws']].iloc[0]
    section = (f'{titles[modality]} ({n_samples} participants x {n_trials} windows, '
               f'{n_draws} draws)')
    lines.append(f'| **{section}** |' + ' |' * (len(table_intervals) + 1))
    for method, (label, _) in labels.items():
        sel = sel_mod[(sel_mod.method == method) & sel_mod.interval.isin(table_intervals)].set_index('interval')
        cells = [fmt(sel.loc[iv]) if iv in sel.index else '-' for iv in table_intervals]
        mean = f'{sel.rate.mean():.1%}'.replace('%', '')  # mean over the speed conditions, no CI
        lines.append(f'| {label} | {mean} | ' + ' | '.join(cells) + ' |')
lines += ['',
          'No sequence was shown, so every significant result is a false positive. All tests are '
          'one-sided. A draw counts if a test finds positive sequenceness at any lag (TDLM), or a '
          'positive onset or a negative offset effect (SODA). The SODA t-test per period counts if the '
          'onset or the offset period is significant (two tests). The combined t-test tests '
          '0.5 x onset - 0.5 x offset. The state permutation test compares the group mean with the '
          'maximum over all lags and 99 permuted transition matrices. The mean is the mean of the rates over the '
          'four speed conditions (132-612 ms), without a confidence interval. The 2148 ms condition (SODA only) '
          'is in the csv file.']
with open(out_md, 'w') as f:
    f.write('\n'.join(lines) + '\n')
print(f'Saved {out_md}')
print('\n'.join(lines[4:]))


#%% figure: grouped bars, the test is the group, the speed condition the bar

# the figure leaves out the 2148 ms condition (SODA only) and the state permutation test (TDLM),
# the table above keeps the state permutation test. The mean bar is the mean over the speed conditions in the figure.
plot_intervals = [iv for iv in intervals if iv != 2048]
plot_tests = {modality: {m: l for m, l in labels.items() if m != 'stateperm'}
              for modality, labels in tests.items()}

sns.set_context('paper', font_scale=1.4)
width = 0.15  # the same bar width in both panels
style_mean = dict(facecolor='white', hatch='////', edgecolor='#4d4d4d', linewidth=0.5)  # mean over speeds (no CI)
fig, axs = plt.subplots(1, 2, figsize=[13, 3.9], sharey=True,
                        gridspec_kw={'width_ratios': [len(l) for l in plot_tests.values()]})
for ax, (modality, labels) in zip(axs, plot_tests.items()):
    sel_mod = df_all[df_all.modality == modality]
    ivs = [iv for iv in plot_intervals if iv in sel_mod.interval.values]
    n_bars = len(ivs) + 1  # first bar: mean over all speed conditions
    for g, method in enumerate(labels):
        sel = sel_mod[sel_mod.method == method].set_index('interval').loc[ivs]
        x = g + (np.arange(n_bars) - (n_bars - 1) / 2) * width
        ax.bar(x[0], sel.rate.mean(), width=width * 0.9, **style_mean)
        ax.bar(x[1:], sel.rate, width=width * 0.9, color=[colors[iv] for iv in ivs],
               edgecolor='#4d4d4d', linewidth=0.5)
        ax.errorbar(x[1:], sel.rate, yerr=[sel.rate - sel.ci_low, sel.ci_high - sel.rate],
                    fmt='none', ecolor='#333333', elinewidth=0.9, capsize=2)
    ax.axhline(alpha, c='black', ls='--', lw=1, zorder=0)
    ax.set_xticks(np.arange(len(labels)), [fig_label for _, fig_label in labels.values()])
    n_samples, n_trials = sel_mod[['n_samples', 'n_trials']].iloc[0]
    ax.set_title(f'{titles_short[modality]} ({n_samples} participants × {n_trials} windows)', fontsize=12)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='y', lw=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    sns.despine(ax=ax)
axs[0].set_ylabel('false positive rate')
axs[0].set_ylim(0, None)

for ax, letter in zip(axs, 'AB'):
    ax.text(-0.1, 1.06, letter, transform=ax.transAxes, fontsize=16, fontweight='bold')

handles = [Patch(**style_mean, label='mean')]
handles += [Patch(facecolor=colors[iv], edgecolor='#4d4d4d', linewidth=0.5,
                 label=f'{settings.format_interval(iv)} ms') for iv in plot_intervals]
handles.append(Line2D([], [], c='black', ls='--', lw=1, label='5 %'))
fig.tight_layout(rect=[0, 0.09, 1, 1], w_pad=2)
fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False,
           bbox_to_anchor=(0.5, -0.01), columnspacing=1.5, handlelength=1.5)
savefig(fig, out_png, tight=False)
print(f'Saved {out_png}')
