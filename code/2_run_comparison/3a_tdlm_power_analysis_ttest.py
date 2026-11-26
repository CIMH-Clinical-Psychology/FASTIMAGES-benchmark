#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 12:07:28 2026

Create power contour plots as a function of trial numbers and sample size.

This script uses a one-sided t-test (H1: mean > 0) on the mean sequenceness
within the expected lag +-10 ms. Until 2026-11-24 the t-test was two-sided
(any sign counted), and each draw also had a false positive check (column
`falsepos`), which was removed.

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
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
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed


def bootstrap(sf_window, n_trials, n_samples, n_draws=1000):
    """Bootstrap both participants and trials simultaneously.

    For each draw: sample n_samples participants (with replacement),
    then for each sampled participant sample n_trials trials (with replacement),
    one-sided t-test of the mean sequenceness within the window (expected lag +-10 ms).

    Parameters
    ----------
    sf_window : array [n_subj, n_trials_orig]
        Mean sequenceness within the window for each trial.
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
    """
    n_subj, n_trials_orig = sf_window.shape
    seed = make_seed(n_trials, n_samples)
    rng = np.random.default_rng(seed)

    # pre-draw all indices (the same draws as before)
    subj_idx = rng.integers(0, n_subj, (n_draws, n_samples))
    trial_idx = rng.integers(0, n_trials_orig, (n_draws, n_samples, n_trials))

    # for each sampled participant, average over sampled trials, [n_draws, n_samples]
    sampled = sf_window[subj_idx[:, :, None], trial_idx].mean(-1)
    return ttest_1samp(sampled, 0, axis=1, alternative='greater').pvalue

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

pkl_seq = bids_base.copy().update(processing='trials', suffix='sequenceness',
                                  extension='.pkl.gz')
pkl_out = bids_base.copy().update(processing='ttest', suffix='powercontour',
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

    sf_window = sf[:, :, window].mean(-1)  # [n_subj, n_trials]

    results = pool(delayed(bootstrap)(sf_window, nt, ns, n_draws=n_draws)
                   for nt, ns in tqdm(params))
    # product iterates trials first, then samples -> reshape accordingly
    shape = [len(n_trials), len(n_samples), n_draws]
    ps = np.array(results).reshape(shape)
    power = (ps < 0.05).mean(-1)

    df_iv = to_long_df(power, value_name='power',
                       columns=['n_trials', 'n_samples'],
                       n_trials=n_trials, n_samples=n_samples)
    df_iv['interval'] = iv

    df = pd.concat([df, df_iv])


df.attrs['method'] = 'scipy.stats.ttest_1samp, one-sided (greater), mean of expected lag +-10 ms'
joblib.dump(df, pkl_out.fpath)
# the plots of this test are made by 3a_tdlm_power_analysis_plot.py
