#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 14:12:31 2026

Precompute the first-level TDLM betas for every possible trial window of the
resting state, for each of the four speed conditions.

The false alarm analysis (5a_tdlm_FA_analysis_cluster.py) draws fake trials
from the resting state. To draw new, non-overlapping trials in every bootstrap
draw, the TDLM betas of all windows (step size of one sample, ~30.000 per
participant) are computed here once. Betas are stored instead of sequenceness,
so that any transition matrix (e.g. the participant's own task sequences) can
be applied afterwards with `betas_to_sequenceness`.

Each window is processed exactly like a task trial in 1a_run_tdlm_meg.py: 1a
gets every trial as an epoch of 297 samples (bids_utils.load_fast_sequences),
normalizes the probabilities over the whole epoch and then computes TDLM on the
first `length` samples, with the max lag of the speed condition. The ISI 512
trials are shorter than their `length` (397), so they are analysed completely.
Windows therefore span 297 samples for all speed conditions. Note that 1a
additionally z-scores the sequenceness of each trial across lags, which needs
to be done after `betas_to_sequenceness`.

Cluster usage (one job per participant):
    python 5a_precompute_resting_state_betas.py --subjects 1
    python 5a_precompute_resting_state_betas.py --subjects 1,2,3 --rest rest2

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('..')
import argparse
from importlib.metadata import version
import numpy as np
from tqdm import tqdm
import joblib
import settings
from tdlm.core import _find_betas
from mne_bids import BIDSPath
from joblib import Parallel, delayed

intervals = [32, 64, 128, 512]
normalization = 'lambda x: x/x.mean(0)'  # same as in 1a
n_states = 5

# samples per trial epoch in 1a, from the defaults of bids_utils.load_fast_sequences
# (tmin=3.1 s to tmax=3+(0.512+0.1)*5 s after the cue, at 100 Hz)
sfreq = 100
epoch_samples = int(round((3 + (0.512 + 0.1) * 5) * sfreq)) - int(round(3.1 * sfreq)) + 1
assert epoch_samples == 297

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


def get_window_params(interval):
    """max lag and analysed trial length in samples (100 Hz), same as in 1a"""
    # maximum lag we are interested in is interval + 100 ms plus 50%
    max_lag = int(((interval/10) + 10)*1.5)
    # length = (interval_ms + 100ms image duration) * 5 images + max lag
    length = int((interval+100)*5)//10 + max_lag
    # 1a crops the 297-sample epoch to length, i.e. ISI 512 (397) keeps all of it
    return max_lag, min(length, epoch_samples)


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
    """first-level betas of the first `length` samples of the windows
    proba[start:start+epoch_samples], normalized over the whole window"""
    norm = eval(normalization)
    betas = np.full([len(starts), max_lag, n_states**2], np.nan, dtype=np.float32)
    for i, start in enumerate(starts):
        # normalize probability within the whole epoch, then crop, as in 1a
        window = norm(proba[start:start+epoch_samples, :])[:length]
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
                   'the whole window, TDLM on its first analysed_length[interval] '
                   'samples, as the trials in 1a), shape '
                   '[n_windows, max_lag, n_states**2] for lags 1..max_lag, '
                   'reshaped as in tdlm.compute_1step (Fortran order). '
                   'Use betas_to_sequenceness() to get sequenceness.'}

    for interval in intervals:
        max_lag, length = get_window_params(interval)
        # every window spans a whole epoch, so that the windows can be normalized
        # like the trials in 1a and do not overlap if drawn length apart
        starts = np.arange(len(proba) - epoch_samples + 1)
        chunks = np.array_split(starts, 64)

        betas = pool(delayed(_run_windows)(proba, chunk, length, max_lag)
                     for chunk in tqdm(chunks, f'{subject=} {interval=}'))

        res['betas'][interval] = np.concatenate(betas)
        res['max_lag'][interval] = max_lag
        res['length'][interval] = epoch_samples  # samples each window occupies
        res['analysed_length'][interval] = length

    pkl_out.mkdir(True)
    joblib.dump(res, pkl_out.fpath)
    print(f'Saved {pkl_out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Precompute TDLM betas of all resting state windows')
    parser.add_argument('--subjects',
                        type=lambda s: [f'{int(x):02d}' for x in s.split(',')],
                        default=list(range(1, 31)),
                        help='comma-separated list of subjects')
    parser.add_argument('--rest', type=str, choices=['rest1', 'rest2'], default='rest1',
                        help='which resting state to use (default: pre-task rest1)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()

    for subject in args.subjects:
        precompute_betas(subject, rest=args.rest, overwrite=args.overwrite)
