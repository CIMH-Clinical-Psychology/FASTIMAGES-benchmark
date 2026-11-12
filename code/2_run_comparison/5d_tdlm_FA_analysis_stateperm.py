#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 2026

False Alarm bootstrap analysis - if there's no signal in the data, how does
the false alarm rate behave as a function of sample/trial size?

Same as 5a_tdlm_FA_analysis_cluster.py, but uses the old TDLM state
permutation test with the max threshold (Liu et al. 2020, `plotmax` in
tdlm.plot_sequenceness): the states of the transition matrix are permuted,
for each permutation the group mean sequenceness is computed, and the maximum
of its absolute value across lags and all permutations is the threshold. A
draw is counted as false alarm if the group mean sequenceness of the true
transition matrix exceeds the threshold at any lag (positive direction).

As in 1a, sequenceness is z-scored across lags for each window and
permutation. It is computed on the fly from the first-level betas that were
precomputed with 5a_precompute_resting_state_betas.py. With --prepare, the
betas of all participants are collected once in one .npy per speed condition.

Usage:
    # once, after 5a_precompute_resting_state_betas.py ran for all participants
    python 5a_tdlm_FA_analysis_stateperm.py --prepare
    # cluster: one job per n_samples value, iterates over all n_trials internally
    python 5a_tdlm_FA_analysis_stateperm.py --max_trials 64 --n_samples 15

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
import importlib
import itertools
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import get_rng
from tdlm.utils import seq2tf, num2char
from threadpoolctl import threadpool_limits
from mne_bids import BIDSPath
from joblib import Parallel, delayed

# window parameters of the precomputed betas
precompute = importlib.import_module('5a_precompute_resting_state_betas')

intervals = [32, 64, 128, 512]
subjects = [f'{i:02d}' for i in range(1, 31)]
rest = 'rest1'  # pre-task resting state as control
n_states = 5
n_perms = 100  # including the non-permuted one, same as n_shuf in 1a

# state permutations, the first one is the non-permuted transition matrix
all_perms = np.array(list(itertools.permutations(range(n_states))))
perms = np.vstack([all_perms[:1], get_rng('stateperm').permutation(all_perms[1:])[:n_perms - 1]])

bids_base = BIDSPath(
    root=settings.bids_dir_meg + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# the probabilities of resting states were calculated&stored here in 1a
pkl_rs = bids_base.copy().update(processing='rest', suffix='proba',
                                 extension='.pkl.gz')

# betas of all participants per speed condition and the sequences of the
# windows, created with --prepare
npy_betas = bids_base.copy().update(task=rest, processing='windows',
                                    suffix='betas', extension='.npy')
pkl_seqs = bids_base.copy().update(task=rest, processing='windows',
                                   suffix='seqs', extension='.pkl.gz')


def get_window_params(interval):
    """max lag and window length in samples (100 Hz), as stored by 5a.

    Each window spans a whole 297-sample epoch as the trials in 1a, so that
    windows drawn length apart do not overlap."""
    max_lag, _ = precompute.get_window_params(interval)
    return max_lag, precompute.epoch_samples


def prepare_betas(overwrite=False):
    """Collect the precomputed betas of all participants in one .npy per speed condition."""
    if pkl_seqs.fpath.is_file() and not overwrite:
        print(f'{pkl_seqs} exists already, skipping')
        return

    # the resting states differ by a few samples in length, crop to the shortest
    rs_len = min(len(proba[rest]) for proba in joblib.load(pkl_rs.fpath).values())

    betas_all = {}
    seq_idx = {}
    lengths = {}
    for interval in intervals:
        max_lag, length = get_window_params(interval)
        lengths[interval] = length
        n_windows = rs_len - length + 1
        fname = npy_betas.copy().update(acquisition=f'{interval}').fpath
        fname.parent.mkdir(parents=True, exist_ok=True)
        betas_all[interval] = np.lib.format.open_memmap(
            fname, mode='w+', dtype=np.float32,
            shape=(len(subjects), n_windows, max_lag, n_states**2))
        seq_idx[interval] = np.zeros([len(subjects), n_windows], dtype=np.int8)

    seqs = {interval: [] for interval in intervals}

    for s, subject in enumerate(tqdm(subjects, 'collecting betas')):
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
            seqs_iv = sorted({''.join(num2char(df.trigger.values)) for _, df in df_iv.groupby('idx')})
            assert len(seqs_iv) == 2, f'{subject=} {interval=} {seqs_iv=}'
            seqs[interval] += [seqs_iv]

            betas = res['betas'][interval]
            n_windows = betas_all[interval].shape[1]
            assert res['max_lag'][interval] == betas_all[interval].shape[2]
            assert res['length'][interval] == lengths[interval], \
                f'{subject=} {interval=} betas of 5a have other window length, rerun 5a'
            betas_all[interval][s] = betas[:n_windows]

            # same random assignment of sequences to windows as in
            # 5a_tdlm_FA_analysis_cluster.py --prepare
            seq_idx[interval][s] = get_rng(subject, interval).integers(0, len(seqs_iv), len(betas))[:n_windows]

    for interval in intervals:
        betas_all[interval].flush()

    joblib.dump({'seqs': seqs,          # per interval, [n_subj][2]
                 'seq_idx': seq_idx,    # per interval, [n_subj, n_windows]
                 'length': lengths,
                 'subjects': subjects,
                 'rest': rest}, pkl_seqs.fpath)
    print(f'Saved {pkl_seqs}')


def get_perm_weights(seqs):
    """Weights that map first-level betas to forward sequenceness for each state permutation.

    Same second-level regression as in tdlm.compute_1step, in which the
    transition matrix of permutation rp is tf[rp, :][:, rp].

    Parameters
    ----------
    seqs : list of str
        Sequences, e.g. ['ABCDE', 'EDCBA'].

    Returns
    -------
    weights : np.ndarray [n_seqs, n_states**2, n_perms]
        betas @ weights[i] gives the sequenceness of all permutations of seqs[i].
    """
    squash = lambda arr: np.ravel(arr, 'F')  # same as in tdlm
    weights = np.zeros([len(seqs), n_states**2, len(perms)])
    for i, seq in enumerate(seqs):
        tf = seq2tf(seq)
        tb = tf.T
        for p, rp in enumerate(perms):
            tf_perm = tf[rp, :][:, rp]
            tb_perm = tb[rp, :][:, rp]
            dm = np.vstack([squash(tf_perm), squash(tb_perm), squash(np.eye(n_states)),
                            squash(np.ones([n_states, n_states]))]).T
            weights[i, :, p] = np.linalg.pinv(dm)[0]
    return weights


def draw_windows(rng, n_windows, length, n_trials):
    """Draw starts of n_trials non-overlapping windows, uniformly from all valid sets.

    Draws sorted distinct positions from the slots that remain after reserving
    length-1 samples per window, then shifts the k-th start by k*(length-1).
    """
    n_slots = n_windows - (n_trials - 1) * (length - 1)
    assert n_slots >= n_trials, f'{n_trials=} windows of {length=} do not fit in {n_windows=}'
    starts = np.sort(rng.choice(n_slots, n_trials, replace=False))
    return starts + np.arange(n_trials) * (length - 1)


def bootstrap(betas, weights, seq_idx, length, n_trials, n_samples, n_draws=512, seed=None):
    """Bootstrap both participants and trials from the resting state windows.

    For each draw: sample n_samples participants (without replacement),
    then for each sampled participant n_trials new, non-overlapping windows,
    compute the sequenceness of all state permutations and compare the group
    mean of the true transition matrix to the max threshold.

    Parameters
    ----------
    betas : array [n_subj, n_windows, n_lags, n_states**2]
        First-level betas of all windows for one interval.
    weights : array [n_subj, n_seqs, n_states**2, n_perms]
        Output of get_perm_weights for the sequences of each participant.
    seq_idx : array [n_subj, n_windows]
        Which of the participant's sequences is used for each window.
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
    exceeds : np.ndarray [n_draws]
        Per-draw boolean, whether the group mean sequenceness exceeded the
        max threshold at any lag.
    """
    n_subj, n_windows, n_features, _ = betas.shape
    assert n_samples <= n_subj, f'cannot draw {n_samples=} without replacement from {n_subj=}'
    rng = np.random.default_rng(seed)

    exceeds = []
    # runs in threads, prevent oversubscription by numpy's BLAS
    with threadpool_limits(1):
        for draw in range(n_draws):
            subj_idx = rng.choice(n_subj, n_samples, replace=False)
            trial_idx = np.array([draw_windows(rng, n_windows, length, n_trials) for _ in subj_idx])

            # sequenceness of every window for all permutations, [n_samples, n_trials, n_lags, n_perms]
            betas_sampled = betas[subj_idx[:, None], trial_idx]
            weights_sampled = weights[subj_idx[:, None], seq_idx[subj_idx[:, None], trial_idx]]
            sf = betas_sampled @ weights_sampled

            # zscore each window and permutation across lags, as the trials in 1a
            sf = (sf - sf.mean(2, keepdims=True)) / sf.std(2, keepdims=True)

            # mean over trials and participants -> group mean sequenceness, [n_lags, n_perms]
            sf_mean = sf.mean((0, 1))

            # max threshold: maximum across lags and permutations, as in tdlm.plot_sequenceness
            thresh_max = np.abs(sf_mean[:, 1:]).max()
            exceeds.append((sf_mean[:, 0] > thresh_max).any())
    return np.array(exceeds)


def run_fa_contour(max_trials, n_samples, n_draws=512, overwrite=False):
    """Compute false alarm rate for all n_trials in [2, max_trials] at fixed n_samples."""
    assert pkl_seqs.fpath.is_file(), f'File not found, run with --prepare first: {pkl_seqs.fpath}'
    pkl_out = bids_base.copy().update(processing='stateperm',
                                      suffix='falsealarm',
                                      task=f'{n_samples}',
                                      extension='.pkl.gz')
    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{n_samples=} exists already, skipping')
        return

    res = joblib.load(pkl_seqs.fpath)

    # threads, so that all workers share the betas in memory
    pool = Parallel(-1, prefer='threads')
    trial_numbers = range(2, max_trials + 1)

    df = pd.DataFrame()

    for iv in intervals:
        betas = np.load(npy_betas.copy().update(acquisition=f'{iv}').fpath)
        weights = np.array([get_perm_weights(seqs) for seqs in res['seqs'][iv]],
                           dtype=np.float32)

        exceeds = pool(delayed(bootstrap)(betas, weights, res['seq_idx'][iv], res['length'][iv],
                                          n_trials, n_samples, n_draws=n_draws,
                                          seed=get_rng(iv, n_trials, n_samples).integers(2**32))
                       for n_trials in tqdm(trial_numbers, f'{iv=}'))
        del betas

        rows = [{'n_trials': n_trials, 'n_samples': n_samples, 'interval': iv,
                 'falsealarm': exceed.mean()}
                for n_trials, exceed in zip(trial_numbers, exceeds)]

        df_out = pd.DataFrame(rows)
        df = pd.concat([df, df_out])

    # add some metadata
    df.attrs['method'] = 'state permutation, max threshold'
    df.attrs['n_perms'] = n_perms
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
    parser = argparse.ArgumentParser(description='TDLM false alarm analysis (state permutation)')
    parser.add_argument('--prepare', action='store_true',
                        help='Collect the precomputed betas in one .npy per speed condition (run once)')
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
        prepare_betas(overwrite=args.overwrite)
    elif args.n_samples is not None:
        run_fa_contour(args.max_trials, args.n_samples,
                       n_draws=args.n_draws, overwrite=args.overwrite)
    else:
        print('Run with --prepare first, then with --n_samples')
