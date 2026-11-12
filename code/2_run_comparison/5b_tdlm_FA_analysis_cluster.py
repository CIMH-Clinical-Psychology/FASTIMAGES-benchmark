#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 10:06:50 2026

False Alarm bootstrap analysis - if there's no signal in the data, how does
the false alarm rate behave as a function of sample/trial size?

Fake trials are taken from the pre-task resting state (rest1), in which no
sequences were shown. The first-level TDLM betas of all possible windows were
precomputed with 5a_precompute_resting_state_betas.py. With --prepare, these
are converted once to sequenceness: each window gets one of the two sequences
that the participant saw in this speed condition as transition matrix, and is
z-scored across lags as the trials in 1a.

In each bootstrap draw, n_samples participants are drawn without replacement,
and for each of them n_trials new, non-overlapping windows.

Usage:
    # once, after 5a_precompute_resting_state_betas.py ran for all participants
    python 5a_tdlm_FA_analysis_cluster.py --prepare
    # cluster: one job per n_samples value, iterates over all n_trials internally
    python 5a_tdlm_FA_analysis_cluster.py --max_trials 64 --n_samples 15

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
import importlib
import warnings
import mne
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import get_rng
from tdlm.utils import seq2tf, num2char
from scipy.stats import zscore
from mne_bids import BIDSPath
from mne.stats import permutation_cluster_1samp_test
from joblib import Parallel, delayed

# module name starts with a digit, so it cannot be imported with `import`
precompute = importlib.import_module('5a_precompute_resting_state_betas')

warnings.filterwarnings('ignore', message='No cluster found.*')

intervals = [32, 64, 128, 512]
subjects = [f'{i:02d}' for i in range(1, 31)]
rest = 'rest1'  # pre-task resting state as control

bids_base = BIDSPath(
    root=settings.bids_dir_meg + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# z-scored sequenceness of all resting state windows, created with --prepare
pkl_sf = bids_base.copy().update(task=rest, processing='windows',
                                 suffix='sequenceness', extension='.pkl.gz')


def prepare_sequenceness(overwrite=False):
    """Convert the precomputed betas of all windows to z-scored forward sequenceness."""
    if pkl_sf.fpath.is_file() and not overwrite:
        print(f'{pkl_sf} exists already, skipping')
        return

    sf_windows = {interval: [] for interval in intervals}
    lengths = {}

    for subject in tqdm(subjects, 'converting betas to sequenceness'):
        pkl_betas = bids_base.copy().update(subject=subject, task=rest,
                                            processing='windows', suffix='betas',
                                            extension='.pkl.gz')
        assert pkl_betas.fpath.is_file(), \
            f'File not found, did 5a_precompute_resting_state_betas.py run? {pkl_betas.fpath}'
        res = joblib.load(pkl_betas.fpath)

        # read the behaviour directly, bids_utils needs the BIDS layout (NO_PRELOADING)
        beh_tsv = f'{settings.bids_dir_meg}/sub-{subject}/beh/sub-{subject}_task-main_beh.tsv'
        df_beh = pd.read_csv(beh_tsv, sep='\t')
        df_beh = df_beh[(df_beh.condition == 'sequence') & (df_beh.trial_type == 'stimulus')].copy()
        # trigger values of stimuli as in bids_utils.load_behaviour
        df_beh['trigger'] = df_beh['stim_label'].map(settings.trigger_img) - 1
        assert df_beh['trigger'].notna().all(), f'{subject=} unknown stim_label'
        df_beh['trigger'] = df_beh['trigger'].astype(int)
        # five images per trial, as in bids_utils.load_fast_sequences
        df_beh['idx'] = np.repeat(np.arange(64), 5)

        for interval in intervals:
            # the sequences that the participant saw in this speed condition (two each)
            df_iv = df_beh[df_beh.interval_time == interval]
            seqs = sorted({''.join(num2char(df.trigger.values)) for _, df in df_iv.groupby('idx')})
            assert len(seqs) == 2, f'{subject=} {interval=} {seqs=}'

            betas = res['betas'][interval]
            lengths[interval] = res['length'][interval]

            # each window gets one of the sequences at random as transition matrix
            seq_idx = get_rng(subject, interval).integers(0, len(seqs), len(betas))
            sf = np.full([len(betas), res['max_lag'][interval] + 1], np.nan)
            for i, seq in enumerate(seqs):
                sf[seq_idx == i], _ = precompute.betas_to_sequenceness(betas[seq_idx == i],
                                                                       seq2tf(seq))

            # zscore each window across lags, as the trials in 1a
            sf = zscore(sf, axis=-1, nan_policy='omit')
            sf_windows[interval] += [sf.astype(np.float32)]

    # the resting states differ by a few samples in length, crop to the shortest
    for interval in intervals:
        n_windows = min(len(sf) for sf in sf_windows[interval])
        sf_windows[interval] = np.array([sf[:n_windows] for sf in sf_windows[interval]])

    pkl_sf.fpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'sf_windows': sf_windows,  # [n_subj, n_windows, max_lag+1]
                 'length': lengths,
                 'subjects': subjects,
                 'rest': rest}, pkl_sf.fpath)
    print(f'Saved {pkl_sf}')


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
    run a cluster permutation test. If the tests returns a cluster, it's
    counted as significant.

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
        Per-draw p-value: min p of all clusters, or 1.0 if there is no cluster.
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

        # cluster permutation test; tail=1 for positive sequenceness
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='No clusters*',
                                    category=RuntimeWarning)
            t_obs, clusters, cluster_p_values, H0 = permutation_cluster_1samp_test(
                sf_sampled, tail=1, n_permutations=512, seed=rng, verbose=False,
                n_jobs=1)

        ps.append(min(cluster_p_values, default=1.0))
    return np.array(ps)


def run_fa_contour(max_trials, n_samples, n_draws=512, overwrite=False):
    """Compute false alarm rate for all n_trials in [2, max_trials] at fixed n_samples."""
    assert pkl_sf.fpath.is_file(), f'File not found, run with --prepare first: {pkl_sf.fpath}'
    pkl_out = bids_base.copy().update(processing='cluster',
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
    df.attrs['method'] = 'mne.stats.permutation_cluster_1samp_test'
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
    parser = argparse.ArgumentParser(description='TDLM false alarm analysis (cluster)')
    parser.add_argument('--prepare', action='store_true',
                        help='Convert the precomputed betas to sequenceness (run once)')
    parser.add_argument('--max_trials', type=int, default=64,
                        help='Max number of trials to iterate over (2..max_trials)')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='Number of participants to draw (fixed per job, max 30)')
    parser.add_argument('--n_draws', type=int, default=512,
                        help='Number of bootstrap repetitions (default: 512)')

    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()

    if args.prepare:
        prepare_sequenceness(overwrite=args.overwrite)
    elif args.n_samples is not None:
        run_fa_contour(args.max_trials, args.n_samples,
                       n_draws=args.n_draws, overwrite=args.overwrite)
    else:
        print('Run with --prepare first, then with --n_samples')
