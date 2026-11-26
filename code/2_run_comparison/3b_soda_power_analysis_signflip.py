#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 17 2026

Create power contour plots for SODA as a function of trial numbers and sample size.

Uses a one-sided sign-flip permutation t-test (H1: slope > 0) with max-t
correction across all TRs, 1024 sign flips (stats_utils.signflip_onesided).
Backward-period TRs are sign-flipped so both fwd and bkw are tested for
positive effects simultaneously. Power is reported separately for each period.

Until 2026-11-24 this was mne.stats.permutation_t_test with tail=1, which uses
the maximum of |t| as null distribution (about 2.5% instead of 5% for positive
effects), and each draw also had a false positive check (column `falsepos`),
which was removed.

Cluster usage (one job per n_samples value, iterates over all n_trials internally):
    python 3b_soda_power_analysis_signflip.py --max_trials 32 --n_samples 15

Without arguments, prints a message to use the plot script.

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import make_seed
from mne_bids import BIDSPath
from joblib import Parallel, delayed
from stats_utils import signflip_onesided

from settings import subjects_3T as subjects
from settings import intervals_3T as intervals

bids_base = BIDSPath(
    root=settings.bids_dir_3T + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

pkl_slopes = str(bids_base.copy().update(processing='soda', suffix='slopes',
                                          extension='.pkl.gz'))


def bootstrap(slopes, n_trials, n_samples, n_draws=1000):
    """Bootstrap both participants and trials simultaneously.

    For each draw: sample n_samples participants (with replacement),
    then for each sampled participant sample n_trials trials (with replacement),
    run permutation t-test on the full TR curve.

    Parameters
    ----------
    slopes : array [n_subj, n_trials_orig, n_trs]
        Trial-level slopes for one interval (bkw TRs already sign-flipped).
    n_trials : int
        Number of trials to resample per participant.
    n_samples : int
        Number of participants to resample.
    n_draws : int
        Number of bootstrap repetitions.

    Returns
    -------
    ps : np.ndarray [n_draws, n_trs]
        p-value per TR for each draw.
    """
    n_subj, n_trials_orig, n_features = slopes.shape
    seed = make_seed(n_trials, n_samples)
    rng = np.random.default_rng(seed)

    # pre-draw all indices
    subj_idx = rng.integers(0, n_subj, (n_draws, n_samples))
    trial_idx = rng.integers(0, n_trials_orig, (n_draws, n_samples, n_trials))

    ps = np.empty([n_draws, n_features])
    for start in range(0, n_draws, 100):
        d = slice(start, start + 100)
        # for each sampled participant, average over sampled trials, [100, n_samples, n_trs]
        sampled = slopes[subj_idx[d, :, None], trial_idx[d]].mean(2)
        # one-sided signflip test, bkw signs are already flipped
        _, ps[d] = signflip_onesided(sampled, n_permutations=1024, rng=rng)
    return ps


def run_power_contour(max_trials, n_samples, n_draws=1000, overwrite=False):
    """Compute power for all n_trials in [2, max_trials] at fixed n_samples."""
    assert os.path.isfile(pkl_slopes), \
        f'File not found, did 1b script run? {pkl_slopes}'

    pkl_out = bids_base.copy().update(processing='sodasignflip',
                                      suffix='powercontour',
                                      task=f'{n_samples}',
                                      extension='.pkl.gz')

    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{n_samples=} exists already, skipping')
        return

    df_slopes = joblib.load(pkl_slopes)
    n_subj = len(df_slopes.subject.unique())

    pool = Parallel(-1)
    trial_numbers = range(2, max_trials + 1)

    df = pd.DataFrame()

    for iv in intervals:
        print(f'starting with {iv=} for {n_samples=} ')

        tr_fwd = settings.exp_tr[iv]['onset']
        tr_bkw = settings.exp_tr[iv]['offset']

        # extract all slopes for this interval: [n_subj, n_trials, n_trs]
        df_sel = df_slopes[df_slopes.interval == iv].sort_values(
            ['subject', 'trial', 'tr'])
        n_trs = len(df_sel.tr.unique())
        slopes = df_sel.slope.values.reshape([n_subj, -1, n_trs]).copy()

        # flip sign of bkw TRs so both periods test for positive
        slopes[:, :, tr_bkw[0]-1:tr_bkw[1]] *= -1

        ps = pool(delayed(bootstrap)(slopes, nt, n_samples, n_draws=n_draws)
                  for nt in tqdm(trial_numbers))
        ps = np.array(ps)  # [n_trial_sizes, n_draws, n_trs]

        # check significance in fwd period: min p across fwd TRs
        p_fwd = ps[:, :, tr_fwd[0]-1:tr_fwd[1]].min(-1)
        power_fwd = (p_fwd < 0.05).mean(-1)

        # check significance in bkw period: min p across bkw TRs
        p_bkw = ps[:, :, tr_bkw[0]-1:tr_bkw[1]].min(-1)
        power_bkw = (p_bkw < 0.05).mean(-1)

        for period, power in [('fwd', power_fwd), ('bkw', power_bkw)]:
            df_tmp = pd.DataFrame({'n_trials': trial_numbers, 'n_samples': n_samples,
                                   'interval': iv, 'period': period, 'power': power})
            df = pd.concat([df, df_tmp], ignore_index=True)

    # add some metadata
    df.attrs['method'] = ('stats_utils.signflip_onesided: one-sided signflip test, '
                          'max-t across TRs, 1024 sign flips')
    df.attrs['overwrite'] = overwrite
    df.attrs['n_draws'] = n_draws
    df.attrs['max_trials'] = max_trials
    df.attrs['n_samples'] = n_samples
    df.attrs['__file__'] = locals().get('__file__')

    joblib.dump(df, pkl_out.fpath)
    print(f'Saved {pkl_out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SODA power analysis (signflip)')
    parser.add_argument('--max_trials', type=int, default=60,
                        help='Max number of trials to iterate over (2..max_trials)')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='Number of participants to resample (fixed per job)')
    parser.add_argument('--n_draws', type=int, default=1000,
                        help='Number of bootstrap repetitions (default: 1000)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()

    if args.n_samples is not None:
        run_power_contour(args.max_trials, args.n_samples,
                          n_draws=args.n_draws, overwrite=args.overwrite)
    else:
        print('For plotting, run: python 3b_soda_power_analysis_plot.py')
