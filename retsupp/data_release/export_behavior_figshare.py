"""Export the behavioural data of the paper's 28 participants as one tidy table for figshare.

One row per search trial (all trials, also errors and misses), all sessions and runs, built
with the loaders the analyses use: Subject.get_onsets (the exptools2 events.tsv of each run,
onsets from the first scanner pulse) and Subject.get_hpd_locations (the HP location of each
run). The trial list is the run's `target` events; response, RT and accuracy come from the
`feedback` event of the same trial (as in modeling/fit_trialwise_af_gains.build_trials).

Writes, into OUT (default /data/ds-retsupp-figshare, outside the repo):
  retsupp_behavior.tsv   the table
  README.md              design, exclusions, codebook (generated from COLUMNS below), loading
  participants.tsv       participant_id, age, sex, handedness (as on OpenNeuro)

Usage: python -m retsupp.data_release.export_behavior_figshare [--bids-folder /data/ds-retsupp] [--out DIR]
The table is checked against the paper with check_behavior_export.py (no project imports).
"""
import argparse
import os
import os.path as op

import numpy as np
import pandas as pd

from retsupp.data_release.release import get_subjects

LOC = {1.0: 'upper_right', 3.0: 'upper_left', 5.0: 'lower_left', 7.0: 'lower_right'}
RT_MIN, RT_MAX = 0.1, 2.0          # modeling/fit_trialwise_af_gains.py (trial-wise and priming analyses)

# column -> (type, unit, values/coding, description). The README codebook is generated from this.
COLUMNS = {
    'subject': ('string', '', '`sub-03` ... `sub-30`', 'Participant, same labels as the OpenNeuro dataset'),
    'session': ('integer', '', '1, 2', 'MRI session (two visits on different days)'),
    'run': ('integer', '', '1-6', 'Run within the session (sub-20 session 1 and sub-24 session 2 have 5 runs)'),
    'trial_nr': ('integer', '', '1-60', 'Trial number within the run'),
    'onset': ('float', 's', '', 'Search-display onset, from the first scanner pulse of the run'),
    'hp_location': ('string', '', '`upper_right`, `upper_left`, `lower_left`, `lower_right`',
                    'High-probability (HP) distractor location of this run'),
    'target_location': ('string', '', 'as hp_location', 'Location of the target (the item with the odd orientation)'),
    'distractor_location': ('string', '', 'as hp_location, or `absent`',
                            'Location of the colour distractor; `absent` on trials without one'),
    'distractor_condition': ('string', '', '`HP`, `LP`, `absent`',
                             'Distractor at the HP location, at a low-probability (LP) location, or absent'),
    'target_condition': ('string', '', '`HP`, `LP`, `n/a`',
                         'Target at the HP or an LP location; `n/a` on trials without a distractor '
                         '(the paper compares target locations on trials with a distractor)'),
    'target_has_dot': ('boolean', '', '`True`, `False`', 'Whether the target carried the dot (the correct answer)'),
    'response': ('string', '', '`dot`, `no_dot`, `n/a`', 'Button pressed; `n/a` = no response'),
    'correct': ('boolean', '', '`True`, `False`, `n/a`', 'Response matched target_has_dot; `n/a` = no response'),
    'rt': ('float', 's', '`n/a` = no response', 'Response time from search-display onset'),
    'excluded': ('boolean', '', '`True`, `False`',
                 'Left out of the response-time analyses (error or no response)'),
    'exclusion_reason': ('string', '', '`error`, `no_response`, `n/a`', 'Why the trial is excluded'),
    'rt_in_range': ('boolean', '', '`True`, `False`',
                    f'Correct and {RT_MIN:g} s <= rt <= {RT_MAX:g} s: the trials used for intertrial priming '
                    'and the trial-wise analyses'),
    'target_repeat': ('boolean', '', '`True`, `False`',
                      'The target is at the location of the previous trial\'s target (previous trial in the '
                      'same run, whatever its response; False on the first trial of a run)'),
    'distractor_repeat': ('boolean', '', '`True`, `False`',
                          'A distractor is present and at the location of the previous trial\'s distractor '
                          '(previous trial in the same run; False on the first trial of a run)'),
    'target_at_previous_distractor': ('boolean', '', '`True`, `False`',
                                      'The target is at the location of the previous trial\'s distractor'),
}


def as_bool(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, str):
        return {'true': True, 'false': False}[x.strip().lower()]
    return np.nan


def subject_trials(subject, bids_folder):
    from retsupp.utils.data import Subject
    sub = Subject(int(subject), bids_folder=bids_folder)
    hp_per_run = sub.get_hpd_locations()
    rows = []
    for session in (1, 2):
        for run in sub.get_runs(session):
            hp = hp_per_run[(session, run)]
            assert hp in LOC.values(), (subject, session, run, hp)
            ev = sub.get_onsets(session, run)
            targets = ev[ev['event_type'] == 'target'].sort_values('onset')
            fb = ev[ev['event_type'] == 'feedback']
            assert not fb['trial_nr'].duplicated().any() and not targets['trial_nr'].duplicated().any()
            fb = fb.set_index('trial_nr')
            assert set(fb.index) <= set(targets['trial_nr']), (subject, session, run)
            for _, t in targets.iterrows():
                tn = t['trial_nr']
                f = fb.loc[tn] if tn in fb.index else None
                t_loc, d_loc = LOC[t['target_location']], LOC.get(t['distractor_location'], 'absent')
                assert t['distractor_location'] in LOC or t['distractor_location'] == 10.0, t['distractor_location']
                assert t_loc != d_loc
                key = f['response'] if f is not None and isinstance(f['response'], str) else None
                rt = float(f['rt']) if f is not None and not pd.isna(f['rt']) else np.nan
                correct = as_bool(f['correct']) if f is not None else np.nan
                assert (key is None) == np.isnan(rt) == (not isinstance(correct, bool)), (subject, session, run, tn)
                has_dot = as_bool(t['correct_response']) if not pd.isna(t.get('correct_response', np.nan)) \
                    else as_bool(f['correct_response'])
                if key is not None:
                    assert key in ('y', 'b') and correct == ((key == 'b') == has_dot), (subject, session, run, tn)
                rows.append(dict(
                    subject=f'sub-{subject}', session=session, run=run, trial_nr=int(tn), onset=float(t['onset']),
                    hp_location=hp, target_location=t_loc, distractor_location=d_loc,
                    distractor_condition='absent' if d_loc == 'absent' else ('HP' if d_loc == hp else 'LP'),
                    target_condition=np.nan if d_loc == 'absent' else ('HP' if t_loc == hp else 'LP'),
                    target_has_dot=has_dot,
                    # settings/default.yml: keys ["y", "b"] = [no dot, dot]
                    response={'y': 'no_dot', 'b': 'dot'}.get(key, np.nan),
                    correct=correct, rt=rt))
    df = pd.DataFrame(rows)
    df['excluded'] = df['correct'] != True  # noqa: E712
    df['exclusion_reason'] = pd.Series(np.where(df['rt'].isna(), 'no_response', 'error'), index=df.index
                                       ).where(df['excluded'])
    df['rt_in_range'] = (df['correct'] == True) & df['rt'].between(RT_MIN, RT_MAX)  # noqa: E712
    prev = df.groupby(['session', 'run'])[['target_location', 'distractor_location']].shift(1)
    df['target_repeat'] = df['target_location'] == prev['target_location']
    df['distractor_repeat'] = (df['distractor_location'] != 'absent') & \
        (df['distractor_location'] == prev['distractor_location'])
    df['target_at_previous_distractor'] = df['target_location'] == prev['distractor_location']
    return df


def readme(df, participants):
    n_sub = df['subject'].nunique()
    lines = [
        '# Behavioural data: visual search with a high-probability distractor location during pRF mapping (7T fMRI)',
        '',
        'Behavioural data of the paper (title, authors and DOI to be added at publication). The fMRI data of the '
        'same participants, with the same participant labels, are on OpenNeuro (DOI to be added); the analysis '
        'code is at https://github.com/ruffgroup/retinotopic_supression.',
        '',
        '## Design',
        '',
        f'{n_sub} participants, two MRI sessions on different days, 6 runs per session (5 in sub-20 session 1 and '
        'sub-24 session 2), 60 trials per run. On each trial, 8 items appeared on a ring at 4 degrees eccentricity; '
        'the target (the item with the odd orientation) and a colour distractor could appear at the four diagonal '
        'positions, never at the same one, and there was no distractor on 20% of trials. Participants reported '
        'whether the target carried a dot. In each run the distractor appeared more often at one of the four '
        'positions (the high-probability, HP, location; the other three are low-probability, LP); the HP location '
        'changed between blocks of runs. A bar swept the visual field throughout the run (pRF mapping), '
        'independently of the trials.',
        '',
        f'{len(df)} trials. The two pilot participants (sub-01, sub-02; faster bar, different HP schedule) are not '
        'included, as in the paper.',
        '',
        '## Exclusions',
        '',
        'All trials are in the table. Response-time analyses use correct trials with a response '
        '(`excluded == False`): '
        f'{int((~df["excluded"]).sum())} trials; {int((df["exclusion_reason"] == "error").sum())} errors and '
        f'{int((df["exclusion_reason"] == "no_response").sum())} trials without a response are excluded. The '
        f'intertrial-priming and trial-wise analyses further require {RT_MIN:g} s <= rt <= {RT_MAX:g} s '
        f'(`rt_in_range == True`: {int(df["rt_in_range"].sum())} trials'
        + ('; no correct response falls outside this range' if df['rt_in_range'].sum() == (~df['excluded']).sum()
           else '') + ').',
        '',
        '## Columns of `retsupp_behavior.tsv`',
        '',
        '| column | type | unit | values | description |',
        '|---|---|---|---|---|',
    ]
    lines += [f'| `{c}` | {t} | {u} | {v} | {d} |' for c, (t, u, v, d) in COLUMNS.items()]
    lines += [
        '',
        'Missing values are `n/a`. Booleans are `True`/`False`.',
        '',
        '`participants.tsv`: `participant_id`, `age` (years), `sex` (F/M), `handedness` (R/L), as reported.',
        '',
        '## Loading',
        '',
        "- Python: `pandas.read_csv('retsupp_behavior.tsv', sep='\\t', na_values='n/a')`",
        "- R: `read.delim('retsupp_behavior.tsv', na.strings = 'n/a')`",
        "- MATLAB: `readtable('retsupp_behavior.tsv', 'FileType', 'text', 'Delimiter', '\\t', "
        "'TreatAsMissing', 'n/a')`",
        '',
        'Example (Python): the distractor effect of the paper, median over participants of HP minus LP mean RT:',
        '',
        '```python',
        'import pandas as pd',
        "d = pd.read_csv('retsupp_behavior.tsv', sep='\\t', na_values='n/a')",
        "m = d[~d.excluded].groupby(['subject', 'distractor_condition']).rt.mean().unstack() * 1000",
        "print((m['HP'] - m['LP']).median())   # ms",
        '```',
        '',
        '## Not included',
        '',
        'Raw task logs (timestamps, machine paths) and the per-frame logs; the trial events are also in the '
        'OpenNeuro dataset (`*_events.tsv`).',
        '',
        '## Licence',
        '',
        'CC BY 4.0.',
        '',
    ]
    return '\n'.join(lines)


def main(bids_folder, out):
    subjects = get_subjects()
    df = pd.concat([subject_trials(s, bids_folder) for s in subjects], ignore_index=True)
    assert df['subject'].nunique() == 28
    df = df[list(COLUMNS)]
    os.makedirs(out, exist_ok=True)
    tsv = op.join(out, 'retsupp_behavior.tsv')
    df.to_csv(tsv, sep='\t', index=False, na_rep='n/a', float_format='%.4f')
    p = pd.read_csv(op.join(bids_folder, 'participants.tsv'), sep='\t')
    p = p[p['participant_id'].isin(df['subject'].unique())][['participant_id', 'age', 'sex', 'handedness']]
    assert len(p) == 28
    p['age'] = p['age'].astype('Int64')
    p.to_csv(op.join(out, 'participants.tsv'), sep='\t', index=False, na_rep='n/a')
    with open(op.join(out, 'README.md'), 'w') as f:
        f.write(readme(df, p))
    print(f'{tsv}: {len(df)} trials, {df.subject.nunique()} participants')
    print(df['exclusion_reason'].value_counts(dropna=False).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bids-folder', default='/data/ds-retsupp')
    ap.add_argument('--out', default='/data/ds-retsupp-figshare')
    a = ap.parse_args()
    main(a.bids_folder, a.out)
