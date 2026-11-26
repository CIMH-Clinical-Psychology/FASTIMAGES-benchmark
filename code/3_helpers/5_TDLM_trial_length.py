#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TDLM and replay density on the real MEG trials

Reviewer question: TDLM is applied per trial, where each trial contains only one
instance of the sequence, and then averaged across trials. TDLM is usually run
on longer recordings, in which replay events are rare. Here we lower the replay
density (replay events per minute) of the real trials by appending data without
visual activity to each trial.

Each trial of 1a_run_tdlm_meg.py is its TDLM window (from the first image to the
sequence end + max_lag: 85/106/148/397 samples for 132/164/228/612 ms), i.e. one
replay event in 0.85/1.06/1.48/3.97 s = 70.6/56.6/40.5/15.1 events/min. To this
window we append noise until the input has the target densities, which are the
same for all speed conditions (only the densities below that of the condition).

The noise is the late buffer period, 4.0-9.0 s after the first image. During the
buffer only a fixation dot is shown (it appears at the end of the sequence, at
most 3.11 s after the first image), the question appears at 9.17 s at the
earliest (events.tsv, all trials), and the TDLM window of the slowest condition
ends at 3.97 s. Each trial gets its own late buffer first, then those of the next
trials of the participant (5 s each).

The probabilities of the whole input (window + noise) are normalized per class,
as the window in 1a. TDLM per trial with the transition matrix of the trial,
then the sequenceness at the expected lag (+-10 ms) is averaged over the trials
of each condition. ZSCORE = False gives the raw sequenceness, ZSCORE = True
z-scores the sequenceness of each trial across lags first, as in 1a.

No significance tests here. The comparison of TDLM per trial vs. on the
concatenated trials is in 6_TDLM_trial_vs_concatenated.py.

@author: Simon.Kern
"""
import sys; sys.path.append('..')
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import NullLocator
from joblib import Parallel, delayed
from scipy.stats import zscore
from mne_bids import BIDSPath
import tdlm
from tdlm.utils import seq2tf, num2char
import settings
import bids_utils
from meg_utils.decoding import predict_proba_along
from meg_utils.plotting import savefig
from tqdm import tqdm

ZSCORE = False  # True: z-score the sequenceness of each trial across lags, as in zscore/1a_run_tdlm_meg_zscore.py

sns.set_context('paper', font_scale=1.4)

#%% settings
intervals = [32, 64, 128, 512]
subjects = [f'{i:02d}' for i in range(1, 31)]
sfreq = 100
pre = 20                     # first image at sample 20 of the epochs (tmin = 200 ms before it)
tmax = 3.3 + 9.0             # epochs until 9.0 s after the first image (3.3 s after the cue)
noise_start, noise_stop = pre + 400, pre + 900  # late buffer, 4.0-9.0 s after the first image
densities = [60, 40, 30, 20, 15, 10, 7.5, 5, 4, 3]  # target replay densities (events/min)

bids_base = BIDSPath(root=settings.bids_dir_meg + '/derivatives', datatype='results',
                     subject='group', task='main', check=False)
pkl = bids_base.copy().update(processing='triallength', suffix='sequenceness', extension='.pkl.gz')


def tdlm_params(interval):
    """max_lag and TDLM window (samples) as in 1a_run_tdlm_meg.py"""
    max_lag = int(((interval/10) + 10)*1.5)
    length = int((interval+100)*5)//10 + max_lag
    return max_lag, length


def input_lengths(interval):
    """{density (events/min): input length (samples)}: the TDLM window of 1a at its
    own density, and the target densities below it"""
    _, length = tdlm_params(interval)
    own = 60 / (length / sfreq)
    lengths = {own: length}
    lengths.update({d: round(60 / d * sfreq) for d in densities if d < 0.9 * own})
    return lengths


def run_subject(subject):
    """raw sequenceness (lags 0..max_lag) of every trial and density"""
    clf = bids_utils.load_latest_classifier(subject, which='mean')
    load_fast_sequences = getattr(bids_utils.load_fast_sequences, 'func',
                                  bids_utils.load_fast_sequences)  # bypass the cache
    data_x, _, beh = load_fast_sequences(subject, tmax=tmax)
    probas = predict_proba_along(clf, data_x, -1)  # [n_trials, n_times, n_classes]
    assert probas.shape[1] >= noise_stop, f'{subject=} {probas.shape=}'
    # the late buffers of all trials, in the order in which the trials were shown
    noise = [p[noise_start:noise_stop] for p in probas]

    rows = []
    for i, (proba, df_trial) in enumerate(zip(probas, beh, strict=True)):
        interval = int(df_trial.interval_time.values[0])
        max_lag, length = tdlm_params(interval)
        tf = seq2tf(''.join(num2char(df_trial.trigger.values)))
        lengths = input_lengths(interval)
        # own late buffer first, then those of the next trials
        n_seg = -(-(max(lengths.values()) - length) // len(noise[0]))
        appended = np.vstack([noise[(i + k) % len(noise)] for k in range(n_seg)])
        for density, n in lengths.items():
            x = np.vstack([proba[pre:pre + length], appended[:n - length]])
            assert len(x) == n, f'{len(x)=} {n=}'
            x = x / x.mean(0)  # normalization of 1a, over the whole input
            # only the sequenceness of the true transition matrix is used, so no shuffles
            sf = tdlm.compute_1step(x, tf, n_shuf=1, max_lag=max_lag, rng=int(subject))[0][0]
            rows += [{'subject': subject, 'interval': interval, 'trial': i,
                      'density': density, 'own': n == length, 'noise_s': (n - length) / sfreq,
                      'sf': sf}]
    return pd.DataFrame(rows)


#%% compute

df = pd.concat(Parallel(n_jobs=8)(delayed(run_subject)(s) for s in tqdm(subjects)),
               ignore_index=True)
joblib.dump(df, pkl.fpath)

#%% summary: participant means and the group

df = joblib.load(pkl.fpath)
value = 'zscored' if ZSCORE else 'raw'
# z-score each trial across lags (as in 1a) or keep the raw sequenceness
df['curve'] = [zscore(sf, nan_policy='omit') if ZSCORE else sf for sf in df.sf]
df_subj = df.groupby(['subject', 'interval', 'density', 'own']).curve.apply(
    lambda c: np.mean(np.stack(c.values), 0)).reset_index()  # mean curve per participant

rows = []
for (interval, density), d in df_subj.groupby(['interval', 'density']):
    exp_lag = settings.exp_lag[interval]
    curves = np.stack(d.curve.values)  # [subjects, lags 0..max_lag]
    at_lag = curves[:, exp_lag-1:exp_lag+2].mean(1)
    rows += [{'interval': interval, 'density': density, 'own': d.own.iloc[0],
              'mean': at_lag.mean(), 'sem': at_lag.std(ddof=1) / np.sqrt(len(at_lag))}]
df_group = pd.DataFrame(rows).sort_values(['interval', 'density'], ascending=[True, False])
for interval, d in df_group.groupby('interval'):
    own = d[d.own].iloc[0]
    df_group.loc[d.index, 'percent'] = 100 * d['mean'] / own['mean']
    df_group.loc[d.index, 'dilution'] = 100 * d.density / own.density
print(f'sequenceness at the expected lag ({value}), mean of 30 participants')
print(df_group.round({'density': 1, 'mean': 4, 'sem': 4, 'percent': 0, 'dilution': 0}).to_string(index=False))

#%% figure: sequenceness vs replay density

colors = dict(zip(intervals, settings.palette_wittkuhn2))
fig, ax = plt.subplots(figsize=[8, 5.5])
for interval, d in df_group.groupby('interval'):
    c = colors[interval]
    _, length = tdlm_params(interval)
    ax.plot(d.density, d['mean'], c=c, marker='.',
            label=f'{settings.format_interval(interval)} ms (base win {length / sfreq:.1f}s)')
    ax.fill_between(d.density, d['mean'] - d['sem'], d['mean'] + d['sem'], color=c, alpha=0.15, lw=0)
    # the TDLM window of 1a, without noise
    own = d[d.own]
    ax.plot(own.density, own['mean'], 'o', ms=11, mfc=c, mec='black', mew=1.5, zorder=5)
ax.plot([], [], 'o', ms=11, mfc='white', mec='black', mew=1.5, label='window of Figure 3 (no noise)')
ax.axhline(0, c='black', lw=0.5)
ax.set_xscale('log')
ax.set_xticks(densities, [f'{d:g}' for d in densities])
ax.xaxis.set_minor_locator(NullLocator())
ax.invert_xaxis()  # more noise appended to the right
ax.set(xlabel='replay density (events/min)', ylabel=f'sequenceness at expected lag ({value})')
# one replay event per trial: window length per trial (base window + appended noise) = 60 / density
per_event = lambda x: 60 / np.maximum(x, 1e-9)
top = ax.secondary_xaxis('top', functions=(per_event, per_event))
top.set_xticks([60 / d for d in densities], [f'{60 / d:g}' for d in densities])
top.xaxis.set_minor_locator(NullLocator())
top.set_xlabel('window length (s) = base + noise')
ax.legend(fontsize=10, title='sequence speed (n=30 mean+SEM)', title_fontsize=10)
ax.set_title('TDLM on the trials with noise appended',
             fontsize=18, pad=19)
fig.tight_layout()
savefig(fig, settings.plot_dir + '/supplement/tdlm_trial_length' + ('_zscored' if ZSCORE else '') + '.png')
