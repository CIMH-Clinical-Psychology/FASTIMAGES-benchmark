#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 2026

Create power contour plots for SODA as a function of trial numbers and sample size.

Uses ttest_1samp on the mean slope per period (fwd and bkw assessed separately).
For each period the mean slope across the expected TRs is tested against zero,
one-sided in the expected direction: onset (fwd) > 0, offset (bkw) < 0.

Until 2026-11-24 the t-tests were two-sided (any sign counted), and each draw
also had a false positive check (column `falsepos`), which was removed.

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import make_seed, to_long_df
from mne_bids import BIDSPath
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed
from itertools import product

from settings import subjects_3T as subjects
from settings import intervals_3T as intervals


def bootstrap(mean_fwd, mean_bkw, n_trials, n_samples, n_draws=1000):
    """Bootstrap both participants and trials simultaneously.

    For each draw: sample n_samples participants (with replacement),
    then for each sampled participant sample n_trials trials (with replacement),
    average to get one value per participant, run a one-sided ttest_1samp per
    period (fwd: mean > 0, bkw: mean < 0).

    Parameters
    ----------
    mean_fwd, mean_bkw : array [n_subj, n_trials_orig]
        Mean slope in the fwd (onset) and bkw (offset) period per subject and trial.
    n_trials : int
        Number of trials to resample per participant.
    n_samples : int
        Number of participants to resample.
    n_draws : int
        Number of bootstrap repetitions.

    Returns
    -------
    ps_fwd, ps_bkw : np.ndarray [n_draws]
        p-value of each period for each draw.
    """
    n_subj, n_trials_orig = mean_fwd.shape
    seed = make_seed(n_trials, n_samples)
    rng = np.random.default_rng(seed)

    # pre-draw all indices (the same draws as before)
    subj_idx = rng.integers(0, n_subj, (n_draws, n_samples))
    trial_idx = rng.integers(0, n_trials_orig, (n_draws, n_samples, n_trials))

    # for each sampled participant, average over sampled trials, [n_draws, n_samples]
    idx = (subj_idx[:, :, None], trial_idx)
    ps_fwd = ttest_1samp(mean_fwd[idx].mean(-1), 0, axis=1, alternative='greater').pvalue
    ps_bkw = ttest_1samp(mean_bkw[idx].mean(-1), 0, axis=1, alternative='less').pvalue
    return ps_fwd, ps_bkw


#%% run bootstrap power analysis with ttest

bids_base = BIDSPath(
    root=settings.bids_dir_3T + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

pkl_slopes = str(bids_base.copy().update(processing='soda', suffix='slopes',
                                          extension='.pkl.gz'))
pkl_out = bids_base.copy().update(processing='sodattest', suffix='powercontour',
                                   extension='.pkl.gz')

assert os.path.isfile(pkl_slopes), f'File not found, did 1b script run? {pkl_slopes}'

max_trials = 64
max_samples = 80
n_draws = 1000

df_slopes = joblib.load(pkl_slopes)
n_subj = len(df_slopes.subject.unique())

pool = Parallel(-1)

n_trials_range = range(2, max_trials + 1)
n_samples_range = range(2, max_samples + 1)
df = pd.DataFrame()

df_mean = df_slopes.groupby(['subject', 'period', 'interval', 'trial']).mean(True).reset_index()

params = list(product(n_trials_range, n_samples_range))

for iv in intervals:
    tr_fwd = settings.exp_tr[iv]['onset']
    tr_bkw = settings.exp_tr[iv]['offset']
    # extract mean slopes for fwd and bkw periods
    means = {}
    for period in ['bkw', 'fwd']:
        period_slopes = {'fwd': 'onset', 'bkw': 'offset'}[period]
        df_sel = df_mean[(df_mean.interval==iv) & (df_mean.period==period_slopes)]
        df_sel = df_sel.sort_values(['subject', 'trial'])
        means[period] = df_sel.slope.values.reshape([len(subjects), -1])

    results = pool(delayed(bootstrap)(means['fwd'], means['bkw'], nt, ns, n_draws=n_draws)
                   for nt, ns in tqdm(params))
    shape = [len(n_trials_range), len(n_samples_range), n_draws]

    for k, period in enumerate(['fwd', 'bkw']):
        ps = np.array([r[k] for r in results]).reshape(shape)
        power = (ps < 0.05).mean(-1)

        df_iv = to_long_df(power, value_name='power',
                       columns=['n_trials', 'n_samples'],
                       n_trials=n_trials_range, n_samples=n_samples_range)
        df_iv['interval'] = iv
        df_iv['period'] = period
        df = pd.concat([df, df_iv])

df.attrs['method'] = 'scipy.stats.ttest_1samp per period, one-sided (onset > 0, offset < 0)'
joblib.dump(df, pkl_out.fpath)

# the plots of this test are made by 3b_soda_power_analysis_plot.py
