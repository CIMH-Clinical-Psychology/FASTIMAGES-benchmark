#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  5 2026

Visualize the raw resting state classifier timelines of both studies as
heatmaps (classes x time, no interpolation), one figure per participant with
rs1 and rs2 side by side, and show how to work with the exported data.

Works with the output of extract_classifier_timelines.py of both datasets:
    desmrrest-classifier-timelines.csv.gz   (DeSMRRest, classes A-J)
    highspeed-classifier-timelines.csv.gz   (FASTIMAGES, classes face..chair)

The data files (csv.gz + json) are expected in the same folder as this script.
Plots are saved to plots/<dataset>/<subject>.png next to this script.

usage: python visualize_classifier_timelines.py [path/to/*-classifier-timelines.csv.gz ...]

@author: simon.kern
"""
import sys
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#%% Settings

# the data files (csv.gz + json) are expected in the same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_files = sys.argv[1:] if len(sys.argv) > 1 else [
    f'{script_dir}/highspeed-classifier-timelines.csv.gz',
    f'{script_dir}/desmrrest-classifier-timelines.csv.gz']

n_subjects = None  # number of participants to plot per dataset, None = all

for csv_file in csv_files:

    #%% load data

    json_file = csv_file.replace('.csv.gz', '.json')  # companion file with participant info
    dataset = os.path.basename(csv_file).split('-classifier-timelines')[0]

    # long format, one row per sample, one column per class
    df = pd.read_csv(csv_file)

    # these are the metadata columns, all other columns are class probabilities
    meta_cols = ['subject', 'session', 'segment', 'trial', 'interval', 'sample', 'time_s']
    classes = [col for col in df.columns if col not in meta_cols]

    info = json.load(open(json_file)) if os.path.isfile(json_file) else {'participants': {}}
    sfreq = info.get('sfreq', 100)

    subjects = sorted(df.subject.unique())[:n_subjects]
    sessions = list(df.session.unique())  # rs1, rs2 (+ buffer for FASTIMAGES)

    # one png per participant is saved here
    plot_dir = f'{script_dir}/plots/{dataset}'
    os.makedirs(plot_dir, exist_ok=True)

    print(f'{os.path.basename(csv_file)}: {df.subject.nunique()} participants, '
          f'sessions={sessions}, classes={classes}, sfreq={sfreq}')

    #%% example: get the [n_samples x n_classes] array of one participant and session

    df_sel = df[(df.subject==subjects[0]) & (df.session=='rs1')].sort_values('sample')
    proba = df_sel[classes].values  # raw probabilities, [n_samples x n_classes]
    print(f'{subjects[0]} rs1: {proba.shape=}')

    # normalize per class as in Wittkuhn et al (2021) before e.g. running TDLM
    proba_norm = proba / proba.mean(0)

    # FASTIMAGES buffer: one timeline per trial, the sequence of the trial is
    # stored in the json, the csv column trial is the index into 'sequences'
    if 'buffer' in sessions:
        df_trial = df[(df.subject==subjects[0]) & (df.session=='buffer') & (df.trial==0)]
        sequence = info['participants'][subjects[0]]['sequences'][0]
        print(f'{subjects[0]} buffer trial 0: {len(df_trial)} samples, sequence={sequence}')

    #%% heatmaps, one figure per participant, rs1 and rs2 side by side

    for subject in subjects:
        fig, axs = plt.subplots(1, 2, figsize=[16, 3], sharey=True, layout='constrained')

        for ax, session in zip(axs, ['rs1', 'rs2']):
            df_sess = df[(df.subject==subject) & (df.session==session)].sort_values('sample')
            proba = df_sess[classes].values.T  # [n_classes x n_samples]

            # x-axis is the time within the exported timeline. For DeSMRRest it
            # consists of stacked 30-second segments, time_s jumps in between
            t_start = df_sess.time_s.values[0]
            t_end = t_start + len(df_sess) / sfreq
            ax.imshow(proba, aspect='auto', interpolation='none', cmap='viridis',
                      vmin=0, vmax=1, extent=[t_start, t_end, len(classes) - 0.5, -0.5])

            # mark the borders between non-continuous segments
            seg_starts = df_sess['sample'].values[np.diff(df_sess['segment'].values, prepend=0)!=0]
            for seg_start in seg_starts:
                ax.axvline(t_start + seg_start / sfreq, color='white', linewidth=1)

            ax.set_yticks(np.arange(len(classes)), classes)
            xlabel = 'time (s)' if len(seg_starts)==0 else 'time (s), 30-second segments stacked'
            ax.set(title=session, xlabel=xlabel)

        # add participant information from the json, if available
        subj_info = info['participants'].get(subject, {})
        acc = subj_info.get('decoding_accuracy', np.nan)
        fig.suptitle(f'{dataset} {subject}, decoding accuracy={acc:.2f}')
        fig.colorbar(axs[-1].images[0], ax=axs, label='probability')
        png_file = f'{plot_dir}/{subject}.png'
        fig.savefig(png_file, dpi=100)
        plt.close(fig)

    print(f'saved {len(subjects)} figures to {plot_dir}')
