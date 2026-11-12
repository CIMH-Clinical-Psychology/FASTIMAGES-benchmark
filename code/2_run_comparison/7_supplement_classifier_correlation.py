#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 13:26:07 2026

compute spatial correlation of classifiers

The MEG classifiers of 1c_train_localizer_meg.py (variant 'mean', i.e. mean
best C and timepoint across participants) are one L1-regularized logistic
regression per image (one-vs-rest) on the 306 sensors. For the reviewer, we
report how similar the weight maps of the five classifiers are: per
participant, the Pearson correlation between the weights of each pair of
classifiers across all sensors (the L1 penalty sets most weights to zero).

@author: simon.kern
"""

import sys; sys.path.append('..')
import itertools
from tqdm import tqdm
import pandas as pd
import bids_utils
import settings
from settings import layout_MEG as layout
import numpy as np
import seaborn as sns
from meg_utils import plotting
import matplotlib.pyplot as plt
from meg_utils.plotting import savefig
from scipy.stats import pearsonr

sns.set_context('paper', font_scale=1.5)

#%% load the classifier weights

weights = {}

for subject in tqdm(layout.subjects, 'loading classifiers'):
    clf = bids_utils.load_latest_classifier(subject, which='mean')

    # class k is the image with trigger k+1 (settings.img_trigger), which is
    # settings.categories[k] for all participants, so the rows of coef_ are
    # already in the same order across participants
    assert list(clf.classes_) == list(range(len(settings.categories))), \
        f'{subject=} has classes {clf.classes_}'
    weights[subject] = clf.coef_  # [n_classes, n_sensors]

subjects = list(weights)
weights = np.array(list(weights.values()))  # [n_subj, n_classes, n_sensors]
n_subj, n_classes, n_sensors = weights.shape

# fraction of participants in which a sensor has a non-zero weight
weights_mean = np.mean(weights != 0, 0)  # [n_classes, n_sensors]


#%% spatial correlation between classifiers

# first compute per participant the spatial correlation between the different
# classes, then average the correlation across participants

pairs = list(itertools.combinations(range(n_classes), 2))
corrs = np.full([n_subj, n_classes, n_classes], np.nan)  # diagonal stays NaN
for s, w in enumerate(weights):
    for i, j in pairs:
        corrs[s, i, j] = corrs[s, j, i] = pearsonr(w[i], w[j])[0]
corr_pairs = np.array([corrs[:, i, j] for i, j in pairs]).T  # [n_subj, n_pairs]

# average correlations via Fisher's z, across participants for each pair
corr_mean = np.full([n_classes, n_classes], np.nan)
for (i, j), r in zip(pairs, corr_pairs.T):
    corr_mean[i, j] = corr_mean[j, i] = np.tanh(np.arctanh(r).mean())

# summary for the text
corr_subj = corr_pairs.mean(1)  # per participant, mean over pairs
print(f'mean correlation of all classifier pairs: r={np.tanh(np.arctanh(corr_pairs).mean()):.3f} '
      f'(participants: {corr_subj.min():.3f} to {corr_subj.max():.3f}), '
      f'single pairs range {np.nanmin(corr_pairs):.3f} to {np.nanmax(corr_pairs):.3f}')

for (i, j), r in zip(pairs, corr_pairs.T):
    print(f'  {settings.categories[i]:>5}-{settings.categories[j]:<5} '
          f'r={np.tanh(np.arctanh(r).mean()):+.3f} (SD {r.std():.3f})')


#%% figure: active sensors per class (left, 3x2) and correlation matrix (right)

def plot_classifier_mosaic(maps, corr, title, maps_label, corr_title):
    """Sensor maps of the five classes and their average (left, 2 rows x 3
    columns) and the correlation matrix of the classifier weights (right).

    maps : array [n_classes + 1, n_sensors], values between 0 and 1
    corr : array [n_classes, n_classes], diagonal is not shown
    """
    titles = list(settings.categories) + ['average']
    mosaic = [[titles[0], titles[1], titles[2], 'corr'],
              [titles[3], titles[4], titles[5], 'corr']]
    fig, axd = plt.subplot_mosaic(mosaic, figsize=[19, 8], layout='constrained',
                                  width_ratios=[1, 1, 1, 2.1])

    for values, name in zip(maps, titles):
        ax = axd[name]
        sc = plotting.plot_sensors(values, mode='size', vmin=0, vmax=1, ax=ax, title=name)
        # plot_sensors scales the markers with the figure height, set the size
        # directly instead (value 1 -> 200 pt^2)
        sc.set_sizes(200 * values)
        ax.set_aspect('equal')
    fig.colorbar(sc, ax=[axd[t] for t in titles], location='bottom', shrink=0.8,
                 label=maps_label)

    ax = axd['corr']
    df_corr = pd.DataFrame(corr, index=settings.categories, columns=settings.categories)
    sns.heatmap(df_corr, mask=np.eye(len(corr), dtype=bool), annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True, ax=ax,
                cbar_kws={'label': 'correlation of classifier weights', 'location': 'bottom',
                          'shrink': 0.8})
    ax.set(title=corr_title)
    ax.tick_params(axis='y', rotation=0)

    fig.suptitle(title)
    return fig


# five classes + their average
fig = plot_classifier_mosaic(np.vstack([weights_mean, weights_mean.mean(0)]), corr_mean,
                             title='MEG classifiers: active sensors and spatial correlation of the weights',
                             maps_label='fraction of participants with non-zero weight',
                             corr_title=f'spatial correlation, mean across participants (n={n_subj})')
savefig(fig, settings.plot_dir + '/supplement/classifier_weight_correlations.png', tight=False)


#%% same figure for each participant

# sensor maps show how strongly each sensor is used: |weight| relative to the
# largest |weight| of the participant (the sign is not shown), average of
# the five classifiers in the sixth panel
for s, subject in enumerate(tqdm(subjects, 'plotting participants')):
    abs_w = np.abs(weights[s]) / np.abs(weights[s]).max()  # [n_classes, n_sensors]
    fig = plot_classifier_mosaic(np.vstack([abs_w, abs_w.mean(0)]), corrs[s],
                                 title=f'sub-{subject}: MEG classifier weights and their spatial correlation',
                                 maps_label='|weight| relative to the largest |weight| of the participant',
                                 corr_title=f'spatial correlation, sub-{subject}')
    savefig(fig, settings.plot_dir + f'/supplement/classifier_weights_participants/sub-{subject}.png',
            tight=False, save_vector=False)
    plt.close(fig)
