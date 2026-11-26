#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Z-scored version of ../5b_tdlm_FA_analysis.py: the same analysis, but the sequenceness
of each trial is z-scored across lags (as in the published version).
Result files get the suffix _zscore, plots are saved in plots/figures/zscored/
with the suffix _zscored.

TDLM false alarms on the MEG resting state, for the sample of the study.

If there is no sequence in the data, how often do the tests find sequenceness?
Fake trials are windows of the pre-task resting state (rest1) with the analysis
length of 1a (85/106/148/397 samples for ISI 32/64/128/512), in which no
sequences were shown. Their first-level TDLM betas were precomputed with
5a_tdlm_FA_prepare_rest.py, which also assigned one of the two sequences that
the participant saw in each speed condition to every window.

The sample of the study: all 30 participants and 16 windows per participant
(the trials per speed condition of the task). There is no bootstrap of
participants or trial numbers (until 2026-11-23 there was one, with
5x_tdlm_FA_analysis_plot.py for the plots). In each of n_draws draws, every
participant gets 16 new, non-overlapping random windows. The forward
sequenceness of each window is not z-scored across lags (as the trials in 1a)
and averaged over the windows of each participant. On the same draw, four tests
are run. A draw counts as false alarm if the test finds positive forward
sequenceness at any lag:
    cluster:   cluster permutation test across lags, tail=1
    signflip:  permutation t-test per lag with max-t correction across lags
               (two-sided, as in 3a), lags with positive sequenceness
    ttest:     t-test per lag, uncorrected (two-sided, as in 3a), lags with
               positive sequenceness
    stateperm: the old TDLM state permutation test with the max threshold
               (Liu et al. 2020, `plotmax` in tdlm.plot_sequenceness): the
               states of the transition matrix are permuted, for each
               permutation the group mean sequenceness is computed (not
               z-scored, as the true one), and the maximum of its absolute
               value across lags and all permutations is the threshold. Counts
               if the group mean sequenceness of the true transition matrix
               exceeds the threshold at any lag.
The false alarm rate is the share of draws with a false alarm (95% Wilson
confidence interval).

Usage (runs on the VM in a few minutes):
    # after 5a_tdlm_FA_prepare_rest.py ran for all participants and with --collect
    python 5b_tdlm_FA_analysis_zscore.py

@author: simon.kern
"""

import os
os.environ['NO_PRELOADING'] = '1'
import sys; sys.path.append('../..'); sys.path.append('..')  # code/ and 2_run_comparison/
import importlib
import itertools
import warnings
import mne
import scipy
import numpy as np
import pandas as pd
from tqdm import tqdm
import joblib
import matplotlib.pyplot as plt
from meg_utils.plotting import savefig
import settings
from meg_utils.misc import get_rng
from tdlm.utils import seq2tf
from threadpoolctl import threadpool_limits
from mne_bids import BIDSPath
from mne.stats import permutation_cluster_1samp_test, permutation_t_test
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed

# module name starts with a digit, so it cannot be imported with `import`
prepare = importlib.import_module('5a_tdlm_FA_prepare_rest')

warnings.filterwarnings('ignore', message='No cluster found.*')

intervals = [32, 64, 128, 512]
rest = 'rest1'  # pre-task resting state as control
zscore_lags = True  # z-score the sequenceness of each window across lags, as the trials in zscore/1a_run_tdlm_meg_zscore.py
scale_lags = False  # True: divide the sequenceness of each window by its SD across lags
n_trials = 16  # windows per participant: the trials per speed condition of the task (1a)
n_draws = 1000  # random sets of windows
alpha = 0.05
methods = ['cluster', 'signflip', 'ttest', 'stateperm']
n_states = 5
n_perms = 100  # state permutations including the non-permuted one, same as n_shuf in 1a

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

# betas of all windows per speed condition and the sequences of the windows,
# created with 5a_tdlm_FA_prepare_rest.py --collect
npy_betas, pkl_seqs = prepare.get_paths(rest)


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


def load_betas(interval):
    """betas of all windows of one speed condition, memory-mapped, so that the
    parallel workers read the windows they draw from the same file"""
    fname = npy_betas.copy().update(acquisition=f'{interval}').fpath
    # read the file once sequentially (up to 13 GB): the workers read the
    # windows in random order, which is very slow from the network storage
    # unless the file is in the page cache
    with open(fname, 'rb') as f:
        while f.read(2**26):
            pass
    return np.load(fname, mmap_mode='r')


def draw_windows(rng, n_windows, length, n_trials):
    """Draw starts of n_trials non-overlapping windows, uniformly from all valid sets.

    Draws sorted distinct positions from the slots that remain after reserving
    length-1 samples per window, then shifts the k-th start by k*(length-1).
    """
    n_slots = n_windows - (n_trials - 1) * (length - 1)
    assert n_slots >= n_trials, f'{n_trials=} windows of {length=} do not fit in {n_windows=}'
    starts = np.sort(rng.choice(n_slots, n_trials, replace=False))
    return starts + np.arange(n_trials) * (length - 1)


def wilson_ci(k, n, z=1.96):
    """95% Wilson confidence interval of the proportion k/n"""
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def draw_false_alarms(betas, weights, seq_idx, length, n_trials, n_draws=1000, seed=None):
    """Run all tests on random sets of resting-state windows.

    For each draw: for every participant n_trials new, non-overlapping windows,
    compute the sequenceness of all state permutations and run all tests.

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
    n_draws : int
        Number of draws (random sets of windows).
    seed : int
        Seed for the random number generator.

    Returns
    -------
    significant : dict {method: np.ndarray [n_draws]}
        Per-draw boolean, whether the test found positive sequenceness.
    """
    n_subj, n_windows, _, _ = betas.shape
    rng = np.random.default_rng(seed)

    significant = {method: [] for method in methods}
    # prevent oversubscription by numpy's BLAS in the parallel workers
    with threadpool_limits(1):
        for draw in range(n_draws):
            subj_idx = np.arange(n_subj)  # all participants
            trial_idx = np.array([draw_windows(rng, n_windows, length, n_trials) for _ in subj_idx])

            # sequenceness of every window for all permutations, [n_subj, n_trials, n_lags, n_perms]
            betas_sampled = betas[subj_idx[:, None], trial_idx]
            weights_sampled = weights[subj_idx[:, None], seq_idx[subj_idx[:, None], trial_idx]]
            sf = betas_sampled @ weights_sampled
            if zscore_lags:
                sf = (sf - sf.mean(2, keepdims=True)) / sf.std(2, keepdims=True)
            elif scale_lags:
                sf = sf / sf.std(2, keepdims=True)

            # for each participant, average over the windows, [n_subj, n_lags, n_perms]
            sf = sf.mean(1)
            sf_true = sf[..., 0].astype(np.float64)  # the transition matrix of the sequence

            # cluster permutation test across lags, tail=1 for positive sequenceness
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='No clusters*',
                                        category=RuntimeWarning)
                _, _, cluster_p_values, _ = permutation_cluster_1samp_test(
                    sf_true, tail=1, n_permutations=512, seed=rng, verbose=False, n_jobs=1)
            significant['cluster'].append(min(cluster_p_values, default=1.0) < alpha)

            # signflip permutation t-test per lag, max-t corrected, two-sided as in 3a
            t_obs, p, _ = permutation_t_test(sf_true, n_permutations=1024, seed=rng,
                                             verbose=False, n_jobs=1)
            significant['signflip'].append((p[t_obs > 0] < alpha).any())

            # t-test per lag, uncorrected, two-sided as in 3a
            t_obs, p = ttest_1samp(sf_true, 0, axis=0)
            significant['ttest'].append((p[t_obs > 0] < alpha).any())

            # state permutation: group mean sequenceness [n_lags, n_perms] against the
            # maximum across lags and permutations, as in tdlm.plot_sequenceness
            sf_mean = sf.mean(0)
            thresh_max = np.abs(sf_mean[:, 1:]).max()
            significant['stateperm'].append((sf_mean[:, 0] > thresh_max).any())

    return {method: np.array(sig) for method, sig in significant.items()}


pkl_out = bids_base.copy().update(processing='tdlm', suffix='falsealarm_zscore', extension='.pkl.gz')
plot_file = settings.plot_dir + '/figures/zscored/tdlm_falsealarm_zscored.png'
method_labels = {'cluster': 'cluster permutation', 'signflip': 'signflip (max-t)',
                 'ttest': 't-test (uncorrected)', 'stateperm': 'state permutation (max)'}


def run_false_alarms(overwrite=False):
    """False alarm rate of each test for all participants with n_trials windows each."""
    if pkl_out.fpath.is_file() and not overwrite:
        print(f'{pkl_out.fpath.name} exists already, loading it')
        return joblib.load(pkl_out.fpath)
    assert pkl_seqs.fpath.is_file(), \
        f'File not found, run 5a_tdlm_FA_prepare_rest.py --collect first: {pkl_seqs.fpath}'
    res = joblib.load(pkl_seqs.fpath)

    n_jobs = 16
    rows = []
    for iv in intervals:
        betas = load_betas(iv)
        weights = np.array([get_perm_weights(seqs) for seqs in res['seqs'][iv]],
                           dtype=np.float32)
        # the draws in n_jobs chunks, each chunk with its own seed
        chunks = np.array_split(np.arange(n_draws), n_jobs)
        results = Parallel(n_jobs)(
            delayed(draw_false_alarms)(betas, weights, res['seq_idx'][iv], res['length'][iv],
                                       n_trials, n_draws=len(chunk),
                                       seed=get_rng(iv, n_trials, i).integers(2**32))
            for i, chunk in enumerate(tqdm(chunks, f'{iv=}')))
        for method in methods:
            sig = np.concatenate([r[method] for r in results])
            ci_low, ci_high = wilson_ci(sig.sum(), len(sig))
            rows.append({'interval': iv, 'method': method, 'falsealarm': sig.mean(),
                         'ci_low': ci_low, 'ci_high': ci_high, 'n_draws': len(sig),
                         'n_trials': n_trials, 'n_samples': betas.shape[0]})
    df = pd.DataFrame(rows)

    # add some metadata
    df.attrs['method'] = ('cluster: mne.stats.permutation_cluster_1samp_test, '
                          'signflip: mne.stats.permutation_t_test, '
                          'ttest: scipy.stats.ttest_1samp, uncorrected, '
                          'stateperm: state permutation, max threshold')
    df.attrs['mne.version'] = str(mne.__version__)
    df.attrs['scipy.version'] = str(scipy.__version__)
    df.attrs['zscore_lags'] = zscore_lags
    df.attrs['scale_lags'] = scale_lags
    df.attrs['n_perms'] = n_perms
    df.attrs['rest'] = rest
    df.attrs['__file__'] = globals().get('__file__')

    pkl_out.fpath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, pkl_out.fpath)
    print(f'Saved {pkl_out}')
    return df


def plot_false_alarms(df):
    """Bar plot of the false alarm rate per speed condition and test."""
    fig, ax = plt.subplots(figsize=[9, 4.5])
    x = np.arange(len(intervals))
    width = 0.8 / len(methods)
    for j, method in enumerate(methods):
        d = df[df.method == method].set_index('interval').loc[intervals]
        ax.bar(x + (j - (len(methods) - 1) / 2) * width, d.falsealarm, width,
               yerr=[d.falsealarm - d.ci_low, d.ci_high - d.falsealarm], capsize=3,
               label=method_labels[method])
    ax.axhline(alpha, c='black', ls='--', lw=1, label=f'{alpha:.0%}')
    ax.set_xticks(x, [f'{settings.format_interval(iv)} ms' for iv in intervals])
    ax.set(xlabel='sequence speed', ylabel='false alarm rate', ylim=[0, None])
    ax.set_title(f'TDLM (z-scored) on the resting state: {df.n_samples.iloc[0]} participants, '
                 f'{df.n_trials.iloc[0]} trials, {df.n_draws.iloc[0]} draws', fontsize=12)
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(1, 1))
    savefig(fig, plot_file)
    print(f'Saved {plot_file}')


if __name__ == '__main__':
    df = run_false_alarms()
    print(df.round(3).to_string(index=False))
    plot_false_alarms(df)
