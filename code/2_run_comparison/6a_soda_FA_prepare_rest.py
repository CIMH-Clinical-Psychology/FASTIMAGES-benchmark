#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 2026

Precompute the SODA slopes of every possible trial window of the 3T resting
state, as control data for the SODA false alarm analysis
(6b_soda_FA_analysis.py).

Fake trials are taken from the pre-task resting state of session 1, in which no
sequences were shown. The resting state was only decoded with the 'union' mask
(not 'cv' as the task trials in 1b), and is missing for sub-01 to sub-04.

A window has the same length as a sequence trial in 1b (13 TRs) and starts at
every TR. Each window gets one of the 15 sequences that the participant saw in
the task at random (separately per speed condition), and is normalized and
converted to slopes the same way as the trials in 1b_run_soda_fmri.py.

Usage (runs locally in about 3 minutes, most of it loading the BIDS layout):
    python 6a_soda_FA_prepare_rest.py

@author: simon.kern
"""

import sys; sys.path.append('..')
import argparse
import numpy as np
import joblib
from tqdm import tqdm
import settings
import bids_utils
import soda  # SODA-python
from meg_utils.misc import get_rng
from settings import normalization
from mne_bids import BIDSPath

intervals = settings.intervals_3T
# sub-01 to sub-04 have no decoded pre-task resting state in session 1
subjects = [s for s in settings.subjects_3T if int(s) > 4]
session = 1
run = 'pre'
mask = 'union'  # resting state was not decoded with 'cv'
n_trs = 13  # TRs per trial, as in 1b

bids_base = BIDSPath(
    root=settings.bids_dir_3T + '/derivatives',
    datatype='results',
    subject='group',
    task='main',
    check=False
)

# slopes of all windows of the resting state, used by 6b
pkl_rest = bids_base.copy().update(task='rest', processing='windows',
                                   suffix='slopes', extension='.pkl.gz')


def get_sequences(subject):
    """the sequences that the participant saw per speed condition, as class indices"""
    df_trials = bids_utils.load_trial_data_3T(subject, condition='sequence')
    ivs = (df_trials.tITI.astype(float) * 1000).round().astype(int)
    seqs = {}
    for interval in intervals:
        labels = sorted({tuple(x) for x in df_trials.stim_label[ivs == interval]})
        seqs[interval] = [[settings.categories.index(x) for x in seq] for seq in labels]
        assert len(seqs[interval]) == 15, f'{subject=} {interval=} {len(seqs[interval])=}'
    return seqs


def compute_window_slopes(proba, seqs, seq_idx):
    """SODA slopes of the windows proba[i:i+n_trs], with order seqs[seq_idx[i]]"""
    norm = eval(normalization)
    slopes = np.full([len(seq_idx), n_trs], np.nan)
    for i, idx in enumerate(seq_idx):
        # normalize probability within window as the trials in 1b
        window = norm(proba[i:i + n_trs])
        slopes[i] = soda.compute_slopes(window, order=seqs[idx])
    return slopes


def prepare_slopes(overwrite=False):
    """Compute the SODA slopes of all resting state windows of all participants."""
    if pkl_rest.fpath.is_file() and not overwrite:
        print(f'{pkl_rest} exists already, skipping')
        return

    slopes = {interval: [] for interval in intervals}
    seq_idxs = {interval: [] for interval in intervals}
    for subject in tqdm(subjects, 'computing slopes of resting state windows'):
        proba = bids_utils.load_decoding_rest_3T(subject, session=session, run=run,
                                                 mask=mask)  # [n_trs, n_classes]
        seqs = get_sequences(subject)
        n_windows = len(proba) - n_trs + 1
        for interval in intervals:
            # each window gets one of the participant's sequences at random
            seq_idx = get_rng(subject, interval).integers(0, len(seqs[interval]), n_windows)
            slopes[interval] += [compute_window_slopes(proba, seqs[interval], seq_idx)]
            seq_idxs[interval] += [seq_idx]

    # crop to the shortest resting state, in case they differ in length
    n_windows = min(len(s) for s in slopes[intervals[0]])
    for interval in intervals:
        slopes[interval] = np.array([s[:n_windows] for s in slopes[interval]])
        seq_idxs[interval] = np.array([s[:n_windows] for s in seq_idxs[interval]])
        assert not np.isnan(slopes[interval]).any(), f'{interval=} NaN slopes'

    pkl_rest.fpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'slopes': slopes,  # [n_subj, n_windows, n_trs] per interval
                 'seq_idx': seq_idxs,
                 'subjects': subjects,
                 'session': session,
                 'run': run,
                 'mask': mask,
                 'n_trs': n_trs,
                 'normalization': normalization,
                 'info': 'slopes[interval][s, i] are the SODA slopes of the window '
                         'starting at TR i of the resting state of subjects[s]'},
                pkl_rest.fpath)
    print(f'Saved {pkl_rest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Precompute SODA slopes of all 3T resting state windows')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing result files')
    args = parser.parse_args()
    prepare_slopes(overwrite=args.overwrite)
