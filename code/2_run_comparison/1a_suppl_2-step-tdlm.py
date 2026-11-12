# -*- coding: utf-8 -*-
"""
Created on Tue Aug  5 11:34:57 2025

Code to run TDLM (Temporally Delayed Linear Modelling) on MEG data

@author: Simon.Kern
"""
import sys; sys.path.append('..')
import mne
from tqdm import tqdm
import pandas as pd
import bids_utils
import settings
from settings import layout_MEG as layout
import numpy as np
import seaborn as sns
from meg_utils import plotting
import matplotlib.pyplot as plt
from meg_utils import misc
from meg_utils.decoding import predict_proba_along
from meg_utils.plotting import savefig, normalize_lims
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import tdlm
from tdlm.utils import seq2tf, num2char
from scipy.stats import zscore, pearsonr
from joblib import Parallel, delayed
from mne_bids import BIDSPath
import joblib
import pingouin as pg
from mne.stats import permutation_cluster_1samp_test
from mne.stats import permutation_t_test
#%% settings

zscore = lambda x, **kwargs: x

normalization = 'lambda x: x/x.mean(0)'
subjects = [f'sub-{i:02d}' for i in range(1, 31)]
intervals = [32, 64, 128, 512]
palette = sns.color_palette()

bids_base = BIDSPath(
    root=layout.derivatives['derivatives'].root,
    datatype='results',
    subject='group',
    task='main',
    check=False
)

pkl_seq = bids_base.copy().update(processing='trials', suffix='sequenceness2step', extension='.pkl.gz')


try:
    # tr loading precomputed results
    res = joblib.load(pkl_seq)
    sf_trials = res['sf_trials']
    sb_trials = res['sb_trials']
    sf_mean = res['sf_mean']
    sb_mean = res['sb_mean']
    df_seq = res['df_seq']
except FileNotFoundError:
    print('results not computed yet')
stop
#%% run TDLM calculation, save individual trial's sequenceness


df = pd.DataFrame()

sf_trials = {interval: [] for interval in intervals}
sb_trials = {interval: [] for interval in intervals}
sf_mean = {interval: [] for interval in intervals}
sb_mean = {interval: [] for interval in intervals}

# also save in one homungus data frame
df_seq = pd.DataFrame()

for subject in tqdm(layout.subjects, 'calculating TDLM'):
    # load classifier that we previously computed
    # use mean classifier, not individually tuned
    clf = bids_utils.load_latest_classifier(subject, which='mean')

    # load fast sequence trials
    data_x, data_y, beh = bids_utils.load_fast_sequences(subject)
    probas = predict_proba_along(clf, data_x, -1)

    # forward and backward sequenceness saved in here
    sf_subj = {interval: [] for interval in intervals}
    sb_subj = {interval: [] for interval in intervals}

    df_subj = pd.DataFrame()

    # loop through trials and their behaviour
    for proba, df_trial in zip(probas, beh, strict=True):

        # normalize probability within trial as in Wittkuhn et al (2021)
        # i.e. divide by mean probability per class
        proba = eval(normalization)(proba)

        # transition matrix for this specific trial
        tf = seq2tf(''.join(num2char(df_trial.trigger.values)))
        interval = df_trial.interval_time.values[0]

        # maximum lag we are interested in is interval + 100 ms plus 50%
        # ie.. prevent interactions of double time lag from img1 to img3
        # image onsets |-----|-----|--
        # mag lag      |........|
        max_lag = int(((interval/10) + 10)*1.5)
        # CHANGED, take same fixed max lag for all conditions
        # max_lag = 91

        # only analyse the time window up to the length that the images shown
        # else we are analysing the buffer period already.
        # length = (interval_ms + 100ms image duration) * 5 images + mag lag
        length = int((interval+100)*5)//10 + max_lag

        sf_trial, sb_trial = tdlm.compute_2step(proba[:length, :], tf, n_shuf=100,
                                                max_lag=max_lag, rng=int(subject))

        df_subj = pd.concat([df_subj, pd.DataFrame({'sequenceness': sf_trial[0],
                                                   'direction': 'forward',
                                                   'interval': interval,
                                                   'lag': np.arange(max_lag+1)*10}),
                                     pd.DataFrame({'sequenceness': sb_trial[0],
                                                   'direction': 'backward',
                                                   'interval': interval,
                                                   'lag': np.arange(max_lag+1)*10})])

        # zscore trial
        sf_subj[interval] += [zscore(sf_trial, axis=-1, nan_policy='omit')]
        sb_subj[interval] += [zscore(sb_trial, axis=-1, nan_policy='omit')]
    df_subj['subject'] = subject
    df_seq = pd.concat([df_seq, df_subj], ignore_index=True)

    for interval in intervals:
        sf_trials[interval] += [sf_subj[interval]]
        sb_trials[interval] += [sb_subj[interval]]


for interval in intervals:
    sf_trials[interval] = np.array(sf_trials[interval])
    sb_trials[interval] = np.array(sb_trials[interval])
    sf_mean[interval] = np.mean(sf_trials[interval], axis=1)
    sb_mean[interval] = np.mean(sb_trials[interval], axis=1)


joblib.dump({'sf_trials': sf_trials,
             'sb_trials': sb_trials,
             'sf_mean': sf_mean,
             'sb_mean': sb_mean,
             'df_seq': df_seq
             }, pkl_seq.fpath)

#%% overview of mean sequenceness across intervals
res = joblib.load(pkl_seq)
sf_mean = res['sf_mean']
df_seq = res['df_seq']
df_mean = df_seq.groupby(['subject', 'interval', 'lag', 'direction']).mean().reset_index()

fig, ax = plt.subplots(1, 1, figsize=[8, 4])
sns.lineplot(df_mean[df_mean.direction=='forward'], x='lag', y='sequenceness', hue='interval',
             palette=settings.palette_wittkuhn2, ax=ax)
ax.axhline(0, linestyle='--', c='black', alpha=0.3)
ax.set(title='2-step sequenceness at different interval speeds')
ax.set_ylabel('Sequenceness\n(z-scored)')
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, [f'{settings.format_interval(l)} ms' for l in labels],
          title='interval')
savefig(fig, settings.plot_dir + '/supplement/TDLM-2step_sequenceness_MEG.png')

#%% group-level

res = joblib.load(pkl_seq)
sf_trials = res['sf_trials']
sb_trials = res['sb_trials']
sf_mean = res['sf_mean']
sb_mean = res['sb_mean']
df_seq = res['df_seq']

#### sequenceness curves and signflip permutations
max_lags = [np.round(int(((iv/10) + 10))/3).astype(int) for iv in intervals]
mosaic = ''.join([f'{i}'*l for i, l in enumerate (max_lags)])

fig, axs = plt.subplot_mosaic(mosaic, figsize=[18, 4], dpi=80, sharey=True)
# fig, axs = plt.subplots(2, 2, figsize=[14, 8], dpi=80)
axs = list(axs.values())

for i, interval in enumerate(intervals):

    ax = axs[ i]

    tdlm.plotting.plot_sequenceness(sf_mean[interval], sb_mean[interval],
                                    which=['fwd', 'bkw'],
                                    ax=ax, plot95=False, rescale=False)

    # ax.annotate(f'{settings.format_interval(interval)} ms', xy=(0, 0.5), xycoords='axes fraction',
    #             xytext=(-0.2, 0.5), textcoords='axes fraction',
    #             fontsize=12, fontweight='bold', rotation=90,
    #             va='center', ha='center', annotation_clip=False)

    ax.axvspan((interval+100)-10, (interval+100)+10, color='black', alpha=0.3,
               label='expected lag', ymax=0.8)
    # ax.set_ylim([-2, 2])

    ax.set_xticks(np.arange(0, max(ax.get_xticks()), 100))
    ticks = list(ax.get_xticks())
    if interval==512:
        ticks.remove(600)
    ax.set_xticks(ticks + [int(interval+100)])

    for label in ax.get_xticklabels():
        label.set_rotation(45)


    ax.set_ylabel('' if i>0 else 'Sequenceness\n(z-scored)')

    ax.set_title(f'{settings.format_interval(interval)} ms')
    fig.suptitle('TDLM on MEG\n2-step sequenceness during fast sequence presentation')

    # signflip permutation
plotting.normalize_lims(axs, which='y')

for i, interval in enumerate(intervals):
    ax = axs[ i]
    # first check forward sequencenes
    for d, sx in enumerate([sf_mean, sb_mean]):
        direction = 'bkw' if d else 'fwd'
        sx = sx[interval][:, 0, 1:]
        _, pvals, _ = permutation_t_test(sx, seed=i, verbose=False)
        significant= pvals<0.05
        clusters = misc.get_clusters(pvals<0.05, start=1)
        bounds = [b for significant, b in clusters if significant]
        for b1, b2 in bounds:
            ax.axvspan(b1*10-5, b2*10+5, alpha=0.3, linestyle='-', linewidth=3,
                       color=settings.color_bkw if d else settings.color_fwd,
                       ymin=0.9, ymax=1, label=f'{direction} signlip-perm<0.05')

        _, clusters, pvals, _ = permutation_cluster_1samp_test(sx, seed=i, verbose=False)
        clusters = [c[0] for c, p in zip(clusters, pvals) if p<0.05]
        for cl in clusters:
            b1, b2 = cl[0], cl[-1]
            ax.axvspan(b1*10+5, b2*10+15, alpha=0.6, linestyle='--', linewidth=3,
                       color=settings.color_bkw if d else settings.color_fwd,
                       ymin=0.8, ymax=0.9, label=f'{direction} cluster-perm<0.05')
    ax.get_legend().remove()

by_label = {}
for ax in fig.axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        by_label.setdefault(l, h)

fig.legend(by_label.values(), by_label.keys(), loc="upper right", bbox_to_anchor=(1, 0.95))
# fig.tight_layout()
savefig(fig, f'{settings.plot_dir}/supplement/tdlm_2step_all.png')
