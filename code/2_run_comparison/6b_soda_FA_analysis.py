#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

SODA false alarm bootstrap analysis - if there's no signal in the data, how
does the false alarm rate behave as a function of sample/trial size?

Fake trials are 13-TR windows of the pre-task resting state of session 1 of the
3T dataset, in which no sequences were shown. Their slopes were precomputed with
6a_soda_FA_prepare_rest.py. The resting state has only 233 TRs, i.e. 221
possible windows, so windows may overlap by up to 50% (start at least 7 TRs
apart, 6 of 13 TRs shared), which allows up to 32 trials per participant.

In each bootstrap draw, n_samples participants are drawn without replacement,
and for each of them n_trials new windows. On the same draw, the four tests of
the SODA power analysis (3b_soda_power_analysis_*.py) are run with the same
decision rule, using the forward (onset) and backward (offset) TRs of
settings.exp_tr of each speed condition:
    cluster:        cluster permutation test on the full slope curve, offset
                    TRs sign-flipped, tail=1. A period counts if a cluster with
                    p < 0.05 overlaps its TRs.
    signflip:       permutation t-test per TR, offset TRs sign-flipped, tail=1.
                    A period counts if any of its TRs has p < 0.05.
    ttest:          t-test of the mean slope within the period (two-sided).
    ttest_combined: t-test of 0.5*onset - 0.5*offset mean slope (two-sided).
'any' counts a false alarm if the fwd or the bkw period is significant.

Cluster usage (one job per n_samples value, iterates over all n_trials internally):
    python 6b_soda_FA_analysis.py --max_trials 32 --n_samples 15

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
import warnings
import mne
import scipy
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import get_rng
from mne_bids import BIDSPath
from mne.stats import permutation_cluster_1samp_test, permutation_t_test
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed

warnings.filterwarnings('ignore', message='No cluster found.*')
# newer MNE logs 'Use rng= instead of seed=' (info) on every test, but older
# versions only accept seed=, so silence MNE's info messages instead
mne.set_log_level('WARNING')

intervals = settings.intervals_3T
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


def bootstrap(slopes, tr_fwd, tr_bkw, n_trials, n_samples, n_draws=512, seed=None):
    """Bootstrap both participants and trials from the resting state windows.

    For each draw: sample n_samples participants (without replacement), then
    for each sampled participant n_trials new windows, and run all tests.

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
    n_samples : int
        Number of participants to draw.
    n_draws : int
        Number of bootstrap repetitions.
    seed : int
        Seed for the random number generator.

    Returns
    -------
    ps : dict {(method, period): np.ndarray [n_draws]}
        Per-draw p-value of each test and period.
    """
    n_subj, n_windows, n_trs = slopes.shape
    assert n_samples <= n_subj, f'cannot draw {n_samples=} without replacement from {n_subj=}'
    rng = np.random.default_rng(seed)
    mne.set_log_level('WARNING')  # again, as joblib workers don't import this module

    fwd = np.arange(tr_fwd[0] - 1, tr_fwd[1])  # 0-based TR indices
    bkw = np.arange(tr_bkw[0] - 1, tr_bkw[1])
    # flip sign of bkw TRs so both periods test for positive, as in 3b
    sign = np.ones(n_trs)
    sign[bkw] = -1

    ps = {}
    for draw in range(n_draws):
        subj_idx = rng.choice(n_subj, n_samples, replace=False)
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

        # sign-flip permutation t-test per TR, as 3b_soda_power_analysis_signflip.py
        _, p, _ = permutation_t_test(flipped, n_permutations=1024, tail=1,
                                     seed=rng, verbose=False, n_jobs=1)
        ps.setdefault(('signflip', 'fwd'), []).append(p[fwd].min())
        ps.setdefault(('signflip', 'bkw'), []).append(p[bkw].min())

        # t-test on the mean slope per period, as 3b_soda_power_analysis_ttest.py
        mean_fwd = sampled[:, fwd].mean(1)
        mean_bkw = sampled[:, bkw].mean(1)
        ps.setdefault(('ttest', 'fwd'), []).append(ttest_1samp(mean_fwd, 0).pvalue)
        ps.setdefault(('ttest', 'bkw'), []).append(ttest_1samp(mean_bkw, 0).pvalue)

        # t-test on the combined metric, as 3b_soda_power_analysis_ttest_combined.py
        combined = 0.5 * mean_fwd + 0.5 * (-mean_bkw)
        ps.setdefault(('ttest_combined', 'combined'), []).append(ttest_1samp(combined, 0).pvalue)

    return {key: np.array(p) for key, p in ps.items()}


def run_fa_contour(max_trials, n_samples, n_draws=512, overwrite=False):
    """Compute false alarm rates for all n_trials in [2, max_trials] at fixed n_samples."""
    assert pkl_rest.fpath.is_file(), \
        f'File not found, did 6a_soda_FA_prepare_rest.py run? {pkl_rest.fpath}'
    pkl_out = bids_base.copy().update(processing='soda',
                                      suffix='falsealarm',
                                      task=f'{n_samples}',
                                      extension='.pkl.gz')
    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{n_samples=} exists already, skipping')
        return

    res = joblib.load(pkl_rest.fpath)

    pool = Parallel(-1)
    trial_numbers = range(2, max_trials + 1)

    df = pd.DataFrame()
    for iv in intervals:
        tr_fwd = settings.exp_tr[iv]['onset']
        tr_bkw = settings.exp_tr[iv]['offset']
        slopes = res['slopes'][iv]  # [n_subj, n_windows, n_trs]

        results = pool(delayed(bootstrap)(slopes, tr_fwd, tr_bkw, n_trials, n_samples,
                                          n_draws=n_draws,
                                          seed=get_rng(iv, n_trials, n_samples).integers(2**32))
                       for n_trials in tqdm(trial_numbers, f'{iv=}'))

        rows = []
        for n_trials, ps in zip(trial_numbers, results):
            # false alarm in either period, for the tests that check both
            for method in ['cluster', 'signflip', 'ttest']:
                ps[(method, 'any')] = np.minimum(ps[(method, 'fwd')], ps[(method, 'bkw')])
            for (method, period), p in ps.items():
                rows.append({'n_trials': n_trials, 'n_samples': n_samples,
                             'interval': iv, 'method': method, 'period': period,
                             'falsealarm': (p < 0.05).mean()})
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)

    # add some metadata
    df.attrs['method'] = 'cluster, signflip, ttest, ttest_combined as in 3b'
    df.attrs['mne.version'] = str(mne.__version__)
    df.attrs['scipy.version'] = str(scipy.__version__)
    df.attrs['overwrite'] = overwrite
    df.attrs['n_draws'] = n_draws
    df.attrs['max_trials'] = max_trials
    df.attrs['n_samples'] = n_samples
    df.attrs['min_distance'] = min_distance
    df.attrs['rest'] = f"ses-{res['session']:02d} run-{res['run']}, mask {res['mask']}"
    df.attrs['__file__'] = globals().get('__file__')

    pkl_out.fpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, pkl_out.fpath)
    print(f'Saved {pkl_out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SODA false alarm analysis on the 3T resting state')
    parser.add_argument('--max_trials', type=int, default=32,
                        help='Max number of trials to iterate over (2..max_trials, at most 32)')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='Number of participants to draw (fixed per job, max 36)')
    parser.add_argument('--n_draws', type=int, default=512,
                        help='Number of bootstrap repetitions (default: 512)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()

    if args.n_samples is not None:
        run_fa_contour(args.max_trials, args.n_samples,
                       n_draws=args.n_draws, overwrite=args.overwrite)
    else:
        print('Run 6a_soda_FA_prepare_rest.py first, then this with --n_samples. '
              'For plotting, run: python 6x_soda_FA_analysis_plot.py')
