"""Recompute the paper's behavioural results (Fig. 1c-e) from the exported figshare table alone.

No project imports: pandas + scipy only, so this is what a reader can do with retsupp_behavior.tsv.
Optionally compares the per-participant means with the tables the figure was drawn from
(--rt-table: notes/data/behaviour_rt_2026-11.tsv; --trial-table:
notes/data/trialwise_af_trial_table.tsv.gz).

Usage: python retsupp/data_release/check_behavior_export.py /data/ds-retsupp-figshare/retsupp_behavior.tsv \
           --rt-table notes/data/behaviour_rt_2026-11.tsv --trial-table notes/data/trialwise_af_trial_table.tsv.gz
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats


def summarise(name, diff):
    side = int((np.sign(diff) == np.sign(diff.median())).sum())
    p = stats.wilcoxon(diff).pvalue
    print(f'  {name:32s} median {diff.median():+6.1f} ms, {side}/{len(diff)}, p = {p:.2g}')


def main(tsv, rt_table=None, trial_table=None):
    d = pd.read_csv(tsv, sep='\t', na_values='n/a', keep_default_na=False)
    ok = d[~d['excluded']]
    dist = ok.groupby(['subject', 'distractor_condition'])['rt'].mean().unstack() * 1000
    targ = ok[ok['distractor_condition'] != 'absent'].groupby(['subject', 'target_condition'])['rt'].mean().unstack() * 1000

    v = d[d['rt_in_range']]
    t_rep = v.groupby(['subject', 'target_repeat'])['rt'].mean().unstack() * 1000
    vd = v[v['distractor_condition'] != 'absent']
    d_rep = (vd.groupby(['subject', 'distractor_condition', 'distractor_repeat'])['rt'].mean().unstack()
             .groupby('subject').mean() * 1000)

    print(f'{d.subject.nunique()} participants, {len(d)} trials')
    print('Fig. 1c-e (median within-subject difference, n on the side of the median, Wilcoxon):')
    summarise('distractor HP - LP', dist['HP'] - dist['LP'])
    summarise('distractor LP - absent', dist['LP'] - dist['absent'])
    summarise('distractor HP - absent', dist['HP'] - dist['absent'])
    summarise('target HP - LP', targ['HP'] - targ['LP'])
    summarise('target repeat - switch', t_rep[True] - t_rep[False])
    summarise('distractor repeat - switch', d_rep[True] - d_rep[False])

    if rt_table:
        ref = pd.read_csv(rt_table, sep='\t')
        ref['subject'] = ref['subject'].map(lambda s: f'sub-{int(s):02d}')
        ref = ref[ref['subject'].isin(d['subject'].unique())]
        mine = pd.concat([dist.rename(columns={'absent': 'Absent'}).stack().rename('rt').reset_index()
                          .rename(columns={'distractor_condition': 'condition'}).assign(contrast='distractor'),
                          targ.stack().rename('rt').reset_index().rename(columns={'target_condition': 'condition'})
                          .assign(contrast='target')])
        m = ref.merge(mine, on=['subject', 'condition', 'contrast'], suffixes=('_ref', '_export'))
        assert len(m) == len(ref) == len(mine), (len(m), len(ref), len(mine))
        print(f'per-subject condition means vs {rt_table}: max |diff| = '
              f'{np.abs(m.rt_ref - m.rt_export).max():.2e} ms over {len(m)} values')
    if trial_table:
        tt = pd.read_csv(trial_table, sep='\t')
        tt = tt[tt['roi'] == 'V1']
        tt['subject'] = tt['subject'].map(lambda s: f'sub-{int(s):02d}')
        tt = tt[tt['subject'].isin(d['subject'].unique())]
        assert len(tt) == len(v), (len(tt), len(v))
        t_ref = tt.groupby(['subject', tt['target_repeat'] > 0])['rt'].mean().unstack() * 1000
        ds = tt[tt['trial_type'] != 'none']
        d_ref = ds.groupby(['subject', 'trial_type', ds['dist_repeat'] > 0])['rt'].mean().unstack() \
            .groupby('subject').mean() * 1000
        print(f'priming means vs {trial_table}: max |diff| target = '
              f'{np.abs(t_ref.values - t_rep.loc[t_ref.index].values).max():.2e} ms, distractor = '
              f'{np.abs(d_ref.values - d_rep.loc[d_ref.index].values).max():.2e} ms')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tsv')
    ap.add_argument('--rt-table')
    ap.add_argument('--trial-table')
    a = ap.parse_args()
    main(a.tsv, a.rt_table, a.trial_table)
