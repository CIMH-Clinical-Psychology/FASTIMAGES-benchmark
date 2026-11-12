#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 2026

False Alarm bootstrap analysis - if there's no signal in the data, how does
the false alarm rate behave as a function of sample/trial size?

Same as 5a_tdlm_FA_analysis_cluster.py, but uses a signflip permutation
t-test (max-t correction across lags) instead of the cluster test. A draw is
counted as false alarm if any lag is significant with positive sequenceness.

Fake trials are the precomputed resting state windows, see
5a_tdlm_FA_analysis_cluster.py, which needs to have run with --prepare first.

Usage:
    # cluster: one job per n_samples value, iterates over all n_trials internally
    python 5a_tdlm_FA_analysis_signflip.py --max_trials 64 --n_samples 15

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
import mne
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import get_rng
from mne_bids import BIDSPath
from mne.stats import permutation_t_test
from joblib import Parallel, delayed

intervals = [32, 64, 128, 512]
rest = 'rest1'  # pre-task resting state as control

bids_base = BIDSPath(
    root=settings.bids_dir_meg + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# z-scored sequenceness of all resting state windows, created with
# 5a_tdlm_FA_analysis_cluster.py --prepare
pkl_sf = bids_base.copy().update(task=rest, processing='windows',
                                 suffix='sequenceness', extension='.pkl.gz')


def draw_windows(rng, n_windows, length, n_trials):
    """Draw starts of n_trials non-overlapping windows, uniformly from all valid sets.

    Draws sorted distinct positions from the slots that remain after reserving
    length-1 samples per window, then shifts the k-th start by k*(length-1).
    """
    n_slots = n_windows - (n_trials - 1) * (length - 1)
    assert n_slots >= n_trials, f'{n_trials=} windows of {length=} do not fit in {n_windows=}'
    starts = np.sort(rng.choice(n_slots, n_trials, replace=False))
    return starts + np.arange(n_trials) * (length - 1)


def bootstrap(sf, length, n_trials, n_samples, n_draws=512, seed=None):
    """Bootstrap both participants and trials from the resting state windows.

    For each draw: sample n_samples participants (without replacement),
    then for each sampled participant n_trials new, non-overlapping windows,
    run a signflip permutation t-test across lags. If any lag is significant
    with positive sequenceness, it's counted as significant.

    Parameters
    ----------
    sf : array [n_subj, n_windows, n_lags]
        Window-level sequenceness for one interval.
    length : int
        Length of a window in samples, i.e. minimum distance between starts.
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
    ps : np.ndarray [n_draws]
        Per-draw p-value: min p of all lags with positive sequenceness,
        or 1.0 if there is none.
    """
    n_subj, n_windows, n_features = sf.shape
    assert n_samples <= n_subj, f'cannot draw {n_samples=} without replacement from {n_subj=}'
    rng = np.random.default_rng(seed)

    ps = []
    for draw in range(n_draws):
        subj_idx = rng.choice(n_subj, n_samples, replace=False)
        trial_idx = np.array([draw_windows(rng, n_windows, length, n_trials) for _ in subj_idx])

        # for each sampled participant, average over sampled trials -> mean sequenceness
        sf_sampled = sf[subj_idx[:, None], trial_idx].mean(1)

        # group-level permutation t-test, two-sided as in 3a
        t_obs, p, _ = permutation_t_test(sf_sampled, n_permutations=1024,
                                         seed=rng, verbose=False, n_jobs=1)

        # only count lags with positive sequenceness
        ps.append(min(p[t_obs > 0], default=1.0))
    return np.array(ps)


def run_fa_contour(max_trials, n_samples, n_draws=512, overwrite=False):
    """Compute false alarm rate for all n_trials in [2, max_trials] at fixed n_samples."""
    assert pkl_sf.fpath.is_file(), \
        f'File not found, run 5a_tdlm_FA_analysis_cluster.py --prepare first: {pkl_sf.fpath}'
    pkl_out = bids_base.copy().update(processing='signflip',
                                      suffix='falsealarm',
                                      task=f'{n_samples}',
                                      extension='.pkl.gz')
    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{n_samples=} exists already, skipping')
        return

    res = joblib.load(pkl_sf.fpath)
    sf_windows = res['sf_windows']

    pool = Parallel(-1)
    trial_numbers = range(2, max_trials + 1)

    df = pd.DataFrame()

    for iv in intervals:
        sf = sf_windows[iv][:, :, 1:]  # [n_subj, n_windows, n_lags], drop lag=0

        ps = pool(delayed(bootstrap)(sf, res['length'][iv], n_trials, n_samples,
                                     n_draws=n_draws,
                                     seed=get_rng(iv, n_trials, n_samples).integers(2**32))
                  for n_trials in tqdm(trial_numbers, f'{iv=}'))

        rows = [{'n_trials': n_trials, 'n_samples': n_samples, 'interval': iv,
                 'falsealarm': (p < 0.05).mean()}
                for n_trials, p in zip(trial_numbers, ps)]

        df_out = pd.DataFrame(rows)
        df = pd.concat([df, df_out])

    # add some metadata
    df.attrs['method'] = 'mne.stats.permutation_t_test'
    df.attrs['mne.version'] = str(mne.__version__)
    df.attrs['overwrite'] = overwrite
    df.attrs['n_draws'] = n_draws
    df.attrs['max_trials'] = max_trials
    df.attrs['n_samples'] = n_samples
    df.attrs['rest'] = rest
    df.attrs['__file__'] = globals().get('__file__')

    pkl_out.fpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, pkl_out.fpath)
    print(f'Saved {pkl_out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TDLM false alarm analysis (signflip)')
    parser.add_argument('--max_trials', type=int, default=64,
                        help='Max number of trials to iterate over (2..max_trials)')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='Number of participants to draw (fixed per job, max 30)')
    parser.add_argument('--n_draws', type=int, default=512,
                        help='Number of bootstrap repetitions (default: 512)')

    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()

    if args.n_samples is not None:
        run_fa_contour(args.max_trials, args.n_samples,
                       n_draws=args.n_draws, overwrite=args.overwrite)
    else:
        print('Run with --n_samples')
