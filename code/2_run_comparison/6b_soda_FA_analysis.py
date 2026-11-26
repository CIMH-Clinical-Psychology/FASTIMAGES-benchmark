#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SODA false alarms on the 3T resting state, for the sample of the study.

If there is no sequence in the data, how often do the tests find a SODA effect?
Fake trials are 13-TR windows of the pre-task resting state of session 1 of the
3T dataset, in which no sequences were shown. Their slopes were precomputed with
6a_soda_FA_prepare_rest.py. The resting state has only 233 TRs, i.e. 221
possible windows, so windows may overlap by up to 50% (start at least 7 TRs
apart, 6 of 13 TRs shared).

The sample of the study: all participants with a resting state (36 of 40) and
15 windows per participant (the trials per speed condition of the task). There
is no bootstrap of participants or trial numbers (until 2026-11-23 there was
one, with 6x_soda_FA_analysis_plot.py for the plots). In each of n_draws draws,
every participant gets 15 new random windows. On the same draw, the four tests
of the SODA power analysis (3b_soda_power_analysis_*.py) are run with the same
decision rule, using the forward (onset) and backward (offset) TRs of
settings.exp_tr of each speed condition:
    cluster:        cluster permutation test on the full slope curve, offset
                    TRs sign-flipped, tail=1. A period counts if a cluster with
                    p < 0.05 overlaps its TRs.
    signflip:       one-sided sign-flip permutation t-test per TR with max-t
                    correction across TRs (stats_utils.signflip_onesided),
                    offset TRs sign-flipped. A period counts if any of its TRs
                    has p < 0.05.
    ttest:          one-sided t-test of the mean slope within the period
                    (onset > 0, offset < 0).
    ttest_combined: one-sided t-test of 0.5*onset - 0.5*offset mean slope (> 0).
'any' counts a false alarm if the fwd or the bkw period is significant.
The false alarm rate is the share of draws with a false alarm (95% Wilson
confidence interval). Until 2026-11-24 the t-tests were two-sided (any sign
counted) and the signflip test was mne.stats.permutation_t_test with tail=1,
which uses max |t| as null distribution (about 2.5% instead of 5%).

Usage (runs on the VM in a few minutes):
    python 6b_soda_FA_analysis.py

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import warnings
import mne
import scipy
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import matplotlib.pyplot as plt
from meg_utils.plotting import savefig
import settings
from meg_utils.misc import get_rng
from mne_bids import BIDSPath
from mne.stats import permutation_cluster_1samp_test
from stats_utils import signflip_onesided
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed

warnings.filterwarnings('ignore', message='No cluster found.*')
# newer MNE logs 'Use rng= instead of seed=' (info) on every test, but older
# versions only accept seed=, so silence MNE's info messages instead
mne.set_log_level('WARNING')

intervals = settings.intervals_3T
n_trials = 15  # windows per participant: the trials per speed condition of the task
n_draws = 1000  # random sets of windows
min_distance = 7  # TRs between window starts, i.e. at most 50% overlap (6 of 13 TRs)

bids_base = BIDSPath(
    root=settings.bids_dir_3T + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# slopes of all resting state windows, created with 6a_soda_FA_prepare_rest.py
pkl_rest = bids_base.copy().update(task='rest', processing='windows',
                                   suffix='slopes', extension='.pkl.gz')


def draw_windows(rng, n_windows, min_distance, n_trials):
    """Draw starts of n_trials windows at least min_distance apart, uniformly from all valid sets.

    Draws sorted distinct positions from the slots that remain after reserving
    min_distance-1 positions per window, then shifts the k-th start by
    k*(min_distance-1).
    """
    n_slots = n_windows - (n_trials - 1) * (min_distance - 1)
    assert n_slots >= n_trials, \
        f'{n_trials=} windows with {min_distance=} do not fit in {n_windows=}'
    starts = np.sort(rng.choice(n_slots, n_trials, replace=False))
    return starts + np.arange(n_trials) * (min_distance - 1)


def wilson_ci(k, n, z=1.96):
    """95% Wilson confidence interval of the proportion k/n"""
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def draw_false_alarms(slopes, tr_fwd, tr_bkw, n_trials, n_draws=1000, seed=None):
    """Run all tests on random sets of resting-state windows.

    For each draw: for every participant n_trials new windows, and run all tests.

    Parameters
    ----------
    slopes : array [n_subj, n_windows, n_trs]
        Window-level slopes for one interval.
    tr_fwd : list [start, end]
        1-based TR range of the forward (onset) period.
    tr_bkw : list [start, end]
        1-based TR range of the backward (offset) period.
    n_trials : int
        Number of trials (windows) to draw per participant.
    n_draws : int
        Number of draws (random sets of windows).
    seed : int
        Seed for the random number generator.

    Returns
    -------
    ps : dict {(method, period): np.ndarray [n_draws]}
        Per-draw p-value of each test and period.
    """
    n_subj, n_windows, n_trs = slopes.shape
    rng = np.random.default_rng(seed)
    mne.set_log_level('WARNING')  # again, as joblib workers don't import this module

    fwd = np.arange(tr_fwd[0] - 1, tr_fwd[1])  # 0-based TR indices
    bkw = np.arange(tr_bkw[0] - 1, tr_bkw[1])
    # flip sign of bkw TRs so both periods test for positive, as in 3b
    sign = np.ones(n_trs)
    sign[bkw] = -1

    ps = {}
    for draw in range(n_draws):
        subj_idx = np.arange(n_subj)  # all participants
        trial_idx = np.array([draw_windows(rng, n_windows, min_distance, n_trials)
                              for _ in subj_idx])

        # for each sampled participant, average over sampled trials
        sampled = slopes[subj_idx[:, None], trial_idx].mean(1)  # [n_samples, n_trs]
        flipped = sampled * sign

        # cluster permutation test, as 3b_soda_power_analysis_cluster.py
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='No clusters*',
                                    category=RuntimeWarning)
            _, clusters, cluster_p_values, _ = permutation_cluster_1samp_test(
                flipped, tail=1, n_permutations=512, seed=rng, verbose=False,
                n_jobs=1)
        p_fwd = min([cp for cl, cp in zip(clusters, cluster_p_values)
                     if np.isin(cl[0], fwd).any()], default=1.0)
        p_bkw = min([cp for cl, cp in zip(clusters, cluster_p_values)
                     if np.isin(cl[0], bkw).any()], default=1.0)
        ps.setdefault(('cluster', 'fwd'), []).append(p_fwd)
        ps.setdefault(('cluster', 'bkw'), []).append(p_bkw)

        # one-sided sign-flip permutation t-test per TR, as 3b_soda_power_analysis_signflip.py
        _, p = signflip_onesided(flipped, n_permutations=1024, rng=rng)
        ps.setdefault(('signflip', 'fwd'), []).append(p[fwd].min())
        ps.setdefault(('signflip', 'bkw'), []).append(p[bkw].min())

        # one-sided t-test on the mean slope per period, as 3b_soda_power_analysis_ttest.py
        mean_fwd = sampled[:, fwd].mean(1)
        mean_bkw = sampled[:, bkw].mean(1)
        ps.setdefault(('ttest', 'fwd'), []).append(
            ttest_1samp(mean_fwd, 0, alternative='greater').pvalue)
        ps.setdefault(('ttest', 'bkw'), []).append(
            ttest_1samp(mean_bkw, 0, alternative='less').pvalue)

        # one-sided t-test on the combined metric, as 3b_soda_power_analysis_ttest_combined.py
        combined = 0.5 * mean_fwd + 0.5 * (-mean_bkw)
        ps.setdefault(('ttest_combined', 'combined'), []).append(
            ttest_1samp(combined, 0, alternative='greater').pvalue)

    return {key: np.array(p) for key, p in ps.items()}


pkl_out = bids_base.copy().update(processing='soda', suffix='falsealarm', extension='.pkl.gz')
plot_file = settings.plot_dir + '/figures/soda_falsealarm.png'
method_labels = {'cluster': 'cluster permutation', 'signflip': 'signflip',
                 'ttest': 't-test per period', 'ttest_combined': 't-test combined'}


def run_false_alarms(overwrite=False):
    """False alarm rate of each test and period for all participants with n_trials windows each."""
    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{pkl_out.fpath.name} exists already, loading it')
        return joblib.load(pkl_out.fpath)
    assert pkl_rest.fpath.is_file(), \
        f'File not found, did 6a_soda_FA_prepare_rest.py run? {pkl_rest.fpath}'
    res = joblib.load(pkl_rest.fpath)

    n_jobs = 16
    rows = []
    for iv in intervals:
        tr_fwd = settings.exp_tr[iv]['onset']
        tr_bkw = settings.exp_tr[iv]['offset']
        slopes = res['slopes'][iv]  # [n_subj, n_windows, n_trs]
        # the draws in n_jobs chunks, each chunk with its own seed
        chunks = np.array_split(np.arange(n_draws), n_jobs)
        results = Parallel(n_jobs)(
            delayed(draw_false_alarms)(slopes, tr_fwd, tr_bkw, n_trials, n_draws=len(chunk),
                                       seed=get_rng(iv, n_trials, i).integers(2**32))
            for i, chunk in enumerate(tqdm(chunks, f'{iv=}')))
        ps = {key: np.concatenate([r[key] for r in results]) for key in results[0]}
        # false alarm in either period, for the tests that check both
        for method in ['cluster', 'signflip', 'ttest']:
            ps[(method, 'any')] = np.minimum(ps[(method, 'fwd')], ps[(method, 'bkw')])
        for (method, period), p in ps.items():
            sig = p < 0.05
            ci_low, ci_high = wilson_ci(sig.sum(), len(sig))
            rows.append({'interval': iv, 'method': method, 'period': period,
                         'falsealarm': sig.mean(), 'ci_low': ci_low, 'ci_high': ci_high,
                         'n_draws': len(sig), 'n_trials': n_trials, 'n_samples': slopes.shape[0]})
    df = pd.DataFrame(rows)

    # add some metadata
    df.attrs['method'] = 'cluster, signflip, ttest, ttest_combined as in 3b'
    df.attrs['mne.version'] = str(mne.__version__)
    df.attrs['scipy.version'] = str(scipy.__version__)
    df.attrs['min_distance'] = min_distance
    df.attrs['rest'] = f"ses-{res['session']:02d} run-{res['run']}, mask {res['mask']}"
    df.attrs['__file__'] = globals().get('__file__')

    pkl_out.fpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, pkl_out.fpath)
    print(f'Saved {pkl_out}')
    return df


def plot_false_alarms(df):
    """Bar plot of the false alarm rate (either period) per speed condition and test."""
    sel = [('cluster', 'any'), ('signflip', 'any'), ('ttest', 'any'), ('ttest_combined', 'combined')]
    fig, ax = plt.subplots(figsize=[10, 4.5])
    x = np.arange(len(intervals))
    width = 0.8 / len(sel)
    for j, (method, period) in enumerate(sel):
        d = df[(df.method == method) & (df.period == period)].set_index('interval').loc[intervals]
        ax.bar(x + (j - (len(sel) - 1) / 2) * width, d.falsealarm, width,
               yerr=[d.falsealarm - d.ci_low, d.ci_high - d.falsealarm], capsize=3,
               label=method_labels[method])
    ax.axhline(0.05, c='black', ls='--', lw=1, label='5%')
    ax.set_xticks(x, [f'{settings.format_interval(iv)} ms' for iv in intervals])
    ax.set(xlabel='sequence speed', ylabel='false positive rate (onset or offset)', ylim=[0, None])
    ax.set_title(f'SODA on the resting state: {df.n_samples.iloc[0]} participants, '
                 f'{df.n_trials.iloc[0]} trials, {df.n_draws.iloc[0]} draws', fontsize=12)
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1, 1))
    savefig(fig, plot_file)
    print(f'Saved {plot_file}')


if __name__ == '__main__':
    df = run_false_alarms()
    print(df.pivot_table(index=['method', 'period'], columns='interval', values='falsealarm').round(3))
    plot_false_alarms(df)
