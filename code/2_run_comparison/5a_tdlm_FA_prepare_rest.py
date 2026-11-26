#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 14:12:31 2026

Prepare the resting state windows for the TDLM false alarm analysis
(5b_tdlm_FA_analysis.py, plots: 5x_tdlm_FA_analysis_plot.py).

The false alarm analysis draws fake trials from the resting state. To draw
new, non-overlapping trials in every bootstrap draw, the first-level TDLM betas
of all windows (step size of one sample, ~30.000 per participant) are computed
here once, per participant. Betas are stored instead of sequenceness, so that
any transition matrix (the participant's own task sequences and their state
permutations) can be applied afterwards with `betas_to_sequenceness`.

Each window is processed exactly like a task trial in 1a_run_tdlm_meg.py: 1a
takes the analysis window of each trial (`length` samples from the first image,
i.e. the sequence plus max_lag), normalizes the probabilities over this window
and computes TDLM with the max lag of the speed condition. Windows therefore
span `length` samples (85/106/148/397 for ISI 32/64/128/512). Until 2026-11,
1a and this script used 297-sample windows (normalized over all 297 samples,
TDLM on the first `length` of them, at most 297). The z-scored version
(zscore/1a_run_tdlm_meg_zscore.py, zscore/5b_tdlm_FA_analysis_zscore.py)
z-scores the sequenceness of each trial across lags, which needs to be done
after `betas_to_sequenceness`.

With --collect, the betas of all participants are then collected in one .npy
per speed condition, and every window gets one of the two sequences that the
participant saw in this speed condition (at random) as transition matrix.

Usage:
    # one job per participant
    python 5a_tdlm_FA_prepare_rest.py --subjects 1
    python 5a_tdlm_FA_prepare_rest.py --subjects 1,2,3 --rest rest2
    # once, after all participants ran
    python 5a_tdlm_FA_prepare_rest.py --collect

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
from importlib.metadata import version
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import settings
from meg_utils.misc import get_rng
from tdlm.core import _find_betas
from tdlm.utils import num2char
from mne_bids import BIDSPath
from joblib import Parallel, delayed

intervals = [32, 64, 128, 512]
subjects = [f'{i:02d}' for i in range(1, 31)]
normalization = 'lambda x: x/x.mean(0)'  # same as in 1a
n_states = 5

sfreq = 100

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


def get_paths(rest='rest1'):
    """files written by --collect: the betas of all participants per speed
    condition (.npy, use .update(acquisition=f'{interval}')) and the sequences
    of the windows"""
    npy_betas = bids_base.copy().update(task=rest, processing='windows',
                                        suffix='betas', extension='.npy')
    pkl_seqs = bids_base.copy().update(task=rest, processing='windows',
                                       suffix='seqs', extension='.pkl.gz')
    return npy_betas, pkl_seqs


def get_window_params(interval):
    """max lag and analysed trial length in samples (100 Hz), same as in 1a"""
    # maximum lag we are interested in is interval + 100 ms plus 50%
    max_lag = int(((interval/10) + 10)*1.5)
    # length = (interval_ms + 100ms image duration) * 5 images + max lag
    length = int((interval+100)*5)//10 + max_lag
    # sanity check: the analysis windows of 1a
    assert length == {32: 85, 64: 106, 128: 148, 512: 397}[interval], f'{interval=} {length=}'
    return max_lag, length


def betas_to_sequenceness(betas, tf, tb=None):
    """Compute forward and backward sequenceness from first-level betas.

    Same second-level regression as in tdlm.compute_1step (non-shuffled).

    Parameters
    ----------
    betas : np.ndarray [..., max_lag, n_states**2]
        First-level betas as stored by this script.
    tf : np.ndarray [n_states, n_states]
        Forward transition matrix, e.g. tdlm.seq2tf('ABCDE').
    tb : np.ndarray [n_states, n_states]
        Backward transition matrix. Defaults to tf.T

    Returns
    -------
    sf, sb : np.ndarray [..., max_lag+1]
        Forward and backward sequenceness. Lag 0 is NaN, as in tdlm.
    """
    if tb is None:
        tb = tf.T
    squash = lambda arr: np.ravel(arr, 'F')  # same as in tdlm
    dm = np.vstack([squash(tf), squash(tb), squash(np.eye(n_states)),
                    squash(np.ones([n_states, n_states]))]).T
    bbb = betas @ np.linalg.pinv(dm).T  # [..., max_lag, 4]
    lag0 = np.full(bbb.shape[:-2] + (1,), np.nan)
    sf = np.concatenate([lag0, bbb[..., 0]], axis=-1)
    sb = np.concatenate([lag0, bbb[..., 1]], axis=-1)
    return sf, sb


def _run_windows(proba, starts, length, max_lag):
    """first-level betas of the windows proba[start:start+length],
    each normalized over itself"""
    norm = eval(normalization)
    betas = np.full([len(starts), max_lag, n_states**2], np.nan, dtype=np.float32)
    for i, start in enumerate(starts):
        # normalize probability within the analysed window, as in 1a
        window = norm(proba[start:start+length, :])
        assert len(window) == length, f'{start=} {len(window)=} {length=}'
        # call TDLM subfunction to compute betas. No idea why i called it
        # 'find_betas', as we're computing, not finding them lol
        betas_win = _find_betas(window, n_states, max_lag)
        # reshape to lag x (n_states x n_states), as in tdlm.compute_1step
        betas[i] = np.reshape(betas_win, [max_lag, n_states**2], order='F')
    return betas


def precompute_betas(subject, rest='rest1', overwrite=False):
    """Compute first-level TDLM betas for all windows of one resting state."""
    subject = f'{int(subject):02d}'

    pkl_out = bids_base.copy().update(subject=subject,
                                      task=rest,
                                      processing='windows',
                                      suffix='betas',
                                      extension='.pkl.gz')
    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{subject=} {rest=} exists already, skipping: {pkl_out}')
        return

    assert pkl_rs.fpath.is_file(), f'File not found, did 1a script run? {pkl_rs.fpath}'
    proba = joblib.load(pkl_rs.fpath)[subject][rest]  # [n_times, n_states]
    assert proba.shape[1] == n_states, f'{proba.shape=}'

    pool = Parallel(-1)
    res = {'subject': subject,
           'rest': rest,
           'sfreq': 100,
           'normalization': normalization,
           'tdlm.version': version('tdlm-python'),
           'max_lag': {},
           'length': {},
           'analysed_length': {},
           'betas': {},
           'info': 'betas[interval][i] are the first-level TDLM betas of the window '
                   'proba[i:i+length[interval]] of the resting state (normalized over '
                   'the window, as the trials in 1a), shape '
                   '[n_windows, max_lag, n_states**2] for lags 1..max_lag, '
                   'reshaped as in tdlm.compute_1step (Fortran order). '
                   'Use betas_to_sequenceness() to get sequenceness.'}

    for interval in intervals:
        max_lag, length = get_window_params(interval)
        # windows of the analysis length of 1a, do not overlap if drawn length apart
        starts = np.arange(len(proba) - length + 1)
        chunks = np.array_split(starts, 64)

        betas = pool(delayed(_run_windows)(proba, chunk, length, max_lag)
                     for chunk in tqdm(chunks, f'{subject=} {interval=}'))

        res['betas'][interval] = np.concatenate(betas)
        res['max_lag'][interval] = max_lag
        res['length'][interval] = length  # samples each window occupies
        res['analysed_length'][interval] = length

    pkl_out.mkdir(True)
    joblib.dump(res, pkl_out.fpath)
    print(f'Saved {pkl_out}')


def load_sequences(subject):
    """the two sequences that the participant saw in each speed condition,
    {interval: ['ABCDE', ...]}"""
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

    seqs = {}
    for interval in intervals:
        df_iv = df_beh[df_beh.interval_time == interval]
        seqs[interval] = sorted({''.join(num2char(df.trigger.values)) for _, df in df_iv.groupby('idx')})
        assert len(seqs[interval]) == 2, f'{subject=} {interval=} {seqs[interval]=}'
    return seqs


def collect_betas(rest='rest1', overwrite=False):
    """Collect the betas of all participants in one .npy per speed condition,
    and assign one of the participant's sequences to every window."""
    npy_betas, pkl_seqs = get_paths(rest)
    if pkl_seqs.fpath.is_file() and not overwrite:
        print(f'{pkl_seqs} exists already, skipping')
        return

    # the resting states differ by a few samples in length, crop to the shortest
    rs_len = min(len(proba[rest]) for proba in joblib.load(pkl_rs.fpath).values())
    lengths = {interval: get_window_params(interval)[1] for interval in intervals}
    n_windows = {interval: rs_len - lengths[interval] + 1 for interval in intervals}

    betas_all = {}
    seq_idx = {}
    for interval in intervals:
        max_lag, _ = get_window_params(interval)
        fname = npy_betas.copy().update(acquisition=f'{interval}').fpath
        fname.parent.mkdir(parents=True, exist_ok=True)
        betas_all[interval] = np.lib.format.open_memmap(
            fname, mode='w+', dtype=np.float32,
            shape=(len(subjects), n_windows[interval], max_lag, n_states**2))
        seq_idx[interval] = np.zeros([len(subjects), n_windows[interval]], dtype=np.int8)

    seqs = {interval: [] for interval in intervals}

    for s, subject in enumerate(tqdm(subjects, 'collecting betas')):
        pkl_betas = bids_base.copy().update(subject=subject, task=rest,
                                            processing='windows', suffix='betas',
                                            extension='.pkl.gz')
        assert pkl_betas.fpath.is_file(), \
            f'File not found, run with --subjects {subject} first: {pkl_betas.fpath}'
        res = joblib.load(pkl_betas.fpath)
        seqs_subj = load_sequences(subject)

        for interval in intervals:
            seqs[interval] += [seqs_subj[interval]]
            betas = res['betas'][interval]
            assert res['max_lag'][interval] == betas_all[interval].shape[2]
            assert res['length'][interval] == lengths[interval], \
                f'{subject=} {interval=} betas have another window length, rerun with --overwrite'
            betas_all[interval][s] = betas[:n_windows[interval]]
            # each window gets one of the sequences at random as transition matrix
            seq_idx[interval][s] = get_rng(subject, interval).integers(
                0, len(seqs_subj[interval]), len(betas))[:n_windows[interval]]

    for interval in intervals:
        betas_all[interval].flush()

    joblib.dump({'seqs': seqs,          # per interval, [n_subj][2]
                 'seq_idx': seq_idx,    # per interval, [n_subj, n_windows]
                 'length': lengths,
                 'subjects': subjects,
                 'rest': rest}, pkl_seqs.fpath)
    print(f'Saved {pkl_seqs}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Precompute TDLM betas of all resting state windows')
    parser.add_argument('--subjects',
                        type=lambda s: [f'{int(x):02d}' for x in s.split(',')],
                        default=subjects,
                        help='comma-separated list of subjects')
    parser.add_argument('--collect', action='store_true',
                        help='collect the betas of all participants (run once, after all participants)')
    parser.add_argument('--rest', type=str, choices=['rest1', 'rest2'], default='rest1',
                        help='which resting state to use (default: pre-task rest1)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()

    if args.collect:
        collect_betas(rest=args.rest, overwrite=args.overwrite)
    else:
        for subject in args.subjects:
            precompute_betas(subject, rest=args.rest, overwrite=args.overwrite)
