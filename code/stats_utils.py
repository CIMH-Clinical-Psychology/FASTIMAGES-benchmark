#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistical tests for the power and false alarm analyses (3a, 3b, 5b, 6b).

signflip_onesided: one-sided sign-flip permutation t-test with max-t correction.

Why not mne.stats.permutation_t_test(X, tail=1)? MNE always uses the maximum of
|t| across tests as the null distribution, and tail=1 only drops the negative
side of the observed t. That is a two-sided threshold that counts positive
effects only, i.e. a family-wise error rate of about 2.5% for positive
effects. Here the null distribution is the maximum of t (with sign), so the
family-wise error rate for positive effects is 5%, the same level as the
cluster test with tail=1 and the one-sided t-tests.

The t-values and the variance trick are the same as in MNE
(mne/stats/permutations.py), so with absolute=True the null distribution
is the same as the one of mne.stats.permutation_t_test for the same signs.

@author: simon.kern
"""

import numpy as np


def _signs(n_samples, n_permutations, n_batch, rng):
    """Sign-flip matrices: all 2**n - 1 non-identity patterns if they are fewer
    than n_permutations (shared by the batch), else random signs per batch item.

    Returns
    -------
    signs : array [n_perm, n_samples] (exact) or [n_batch, n_perm, n_samples]
    exact : bool
    """
    if 2**n_samples - 1 <= n_permutations:
        codes = np.arange(1, 2**n_samples)  # 0 is the identity (no sign flipped)
        bits = (codes[:, None] >> np.arange(n_samples)) & 1
        return (1 - 2 * bits).astype(np.float64), True
    signs = rng.integers(0, 2, size=(n_batch, n_permutations, n_samples), dtype=np.int8)
    return (1 - 2 * signs).astype(np.float64), False


def _max_t(X, X2, signs, absolute=False):
    """Maximum t across tests for each sign pattern.

    X : [n_batch, n_samples, n_tests], X2 : [n_batch, n_tests],
    signs : [n_perm, n_samples] or [n_batch, n_perm, n_samples]
    returns [n_batch, n_perm]
    """
    n_samples = X.shape[-2]
    dof_scaling = np.sqrt(n_samples / (n_samples - 1.0))
    mus = np.matmul(signs, X) / n_samples  # [n_batch, n_perm, n_tests]
    stds = np.sqrt(X2[:, None, :] - mus * mus) * dof_scaling
    t = mus / (stds / np.sqrt(n_samples))
    return (np.abs(t) if absolute else t).max(-1)


def signflip_onesided(X, n_permutations=1024, rng=None, batch_size=50, absolute=False):
    """One-sided (upper tail) sign-flip permutation t-test with max-t correction.

    Tests H1: mean > 0 for every test (lag or TR), with the family-wise error
    rate controlled across tests by the maximum of t across tests in each
    permutation. Each batch item (e.g. a bootstrap draw) gets its own random
    sign flips. The observed maximum is part of the null distribution, as in MNE.

    Parameters
    ----------
    X : array [n_samples, n_tests] or [n_batch, n_samples, n_tests]
        Data, e.g. mean sequenceness per participant and lag.
    n_permutations : int
        Number of random sign flips. If 2**n_samples - 1 <= n_permutations,
        all sign patterns are used instead (exact test).
    rng : np.random.Generator | int | None
        Random number generator or seed for the sign flips.
    batch_size : int
        Batch items computed at once (memory: batch_size * n_permutations * n_tests).
    absolute : bool
        If True, use max |t| as null distribution and |t_obs| (two-sided, as
        mne.stats.permutation_t_test with tail=0). Only for testing.

    Returns
    -------
    t_obs : array [n_tests] or [n_batch, n_tests]
    p_values : array [n_tests] or [n_batch, n_tests]
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, dtype=np.float64)
    single = X.ndim == 2
    if single:
        X = X[None]
    n_batch, n_samples, n_tests = X.shape

    t_obs = np.empty([n_batch, n_tests])
    p_values = np.empty([n_batch, n_tests])
    for start in range(0, n_batch, batch_size):
        Xb = X[start:start + batch_size]
        X2 = (Xb**2).mean(1)
        mu0 = Xb.mean(1)
        std0 = np.sqrt(X2 - mu0**2) * np.sqrt(n_samples / (n_samples - 1.0))
        tb = mu0 / (std0 / np.sqrt(n_samples))
        signs, _ = _signs(n_samples, n_permutations, len(Xb), rng)
        h0 = _max_t(Xb, X2, signs, absolute=absolute)
        t_cmp = np.abs(tb) if absolute else tb
        h0 = np.concatenate([h0, t_cmp.max(-1, keepdims=True)], axis=1)  # observed
        h0.sort(axis=1)
        n_h0 = h0.shape[1]
        for i in range(len(Xb)):
            # share of the null distribution >= t_obs
            n_below = np.searchsorted(h0[i], t_cmp[i], side='left')
            p_values[start + i] = (n_h0 - n_below) / n_h0
        t_obs[start:start + batch_size] = tb

    if single:
        return t_obs[0], p_values[0]
    return t_obs, p_values
