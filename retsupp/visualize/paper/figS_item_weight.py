"""Item weight of the main gain-field model (DoG pRFs, zero-sum sustained field, m5_TDS_dS_zs) per area.

The item weight scales the drive of the search items relative to the bar (1 = an item drives a pRF as much as
the bar at the same contrast). It is shared by all voxels of a participant x area and bounded to [0.05, 50]
(retsupp/modeling/fit_cv_ladder_nested.py, ZS_ITEM_MIN and the upper bound of 50).

Writes notes/figures/paper_2026-11/figS_item_weight_n28.{pdf,png,md} and notes/data/item_weight_summary_n28.tsv.

    python -m retsupp.visualize.paper.figS_item_weight
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from retsupp.visualize.paper.paper_style import (FG, MUTED, ROI_COLORS, ROI_ORDER, ROI_X, SINGLE, offset_spines,
                                                 roi_axis, save)

TABLE = 'notes/data/gain_field_parameters_zs_lm_2026-11-13.tsv'
MODEL = 'm5_TDS_dS_zs'
LO, HI = 0.05, 50.0


def boot_median_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return np.percentile(m, [2.5, 97.5])


def summary(d):
    rows = []
    for roi in ROI_ORDER:
        x = d.loc[d.roi == roi, 'item_scale'].to_numpy()
        lo, hi = boot_median_ci(x)
        rows.append(dict(roi=roi, n=len(x), median=np.median(x), ci_low=lo, ci_high=hi,
                         geo_mean=float(np.exp(np.log(x).mean())),
                         n_at_lower=int((x <= LO * 1.02).sum()), n_at_upper=int((x >= HI * 0.98).sum()),
                         n_above_1=int((x > 1).sum()), p_vs_1=stats.wilcoxon(np.log(x)).pvalue))
    return pd.DataFrame(rows)


def main(table, exclude):
    d = pd.read_csv(table, sep='\t')
    d = d[(d.family == 'dog') & (d.model == MODEL) & ~d.subject.isin(exclude)].dropna(subset=['item_scale'])
    s = summary(d)
    s.to_csv('notes/data/item_weight_summary_n28.tsv', sep='\t', index=False, float_format='%.4g')
    print(s.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(SINGLE, 2.3), constrained_layout=True)
    rng = np.random.default_rng(1)
    for r in s.itertuples():
        x = d.loc[d.roi == r.roi, 'item_scale'].to_numpy()
        xs = ROI_X[r.roi] + rng.uniform(-.18, .18, len(x))
        ax.scatter(xs, x, s=5, color=ROI_COLORS[r.roi], alpha=.55, lw=0, zorder=2)
        ax.plot([ROI_X[r.roi]] * 2, [r.ci_low, r.ci_high], color=FG, lw=1, zorder=3)
        ax.plot(ROI_X[r.roi], r.median, 'D', ms=3.5, color=FG, zorder=4)
    ax.axhline(1, color=MUTED, lw=.6, ls=(0, (3, 2)), zorder=1)
    for b in (LO, HI):
        ax.axhline(b, color=MUTED, lw=.5, zorder=1)
    ax.text(ROI_X['TO'] + .45, 1, 'Bar contrast', fontsize=5.5, color=MUTED, va='bottom', ha='left', clip_on=False)
    ax.text(ROI_X['TO'] + .45, HI, 'Bound', fontsize=5.5, color=MUTED, va='bottom', ha='left', clip_on=False)
    ax.text(ROI_X['TO'] + .45, LO, 'Bound', fontsize=5.5, color=MUTED, va='bottom', ha='left', clip_on=False)
    ax.set_yscale('log')
    ax.set_ylim(LO / 1.6, HI * 1.6)
    ax.set_yticks([0.1, 1, 10])
    ax.set_yticklabels(['0.1', '1', '10'])
    ax.set_ylabel('Item weight (× bar)', fontsize=7)
    ax.tick_params(labelsize=6.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    offset_spines(ax)
    roi_axis(ax, right_pad=1.2)

    n = d.subject.nunique()
    meds = ', '.join(f'{r.roi} {r.median:.2f}' for r in s.itertuples())
    legend = (f'**Item weight per area** (main gain-field model: DoG pRFs, zero-sum sustained field, pRFs and gain '
              f'fields fitted jointly; n = {n}). The item weight scales the drive of the search items relative to the '
              f'bar (1, dashed: an item drives a pRF as much as the bar). Dots are participants (log axis; solid lines '
              f'the fit bounds {LO:g} and {HI:g}), diamonds the median and bars its bootstrapped 95% CI (10000 '
              f'resamples). Medians: {meds}. Cells at the lower bound: {int(s.n_at_lower.sum())}, at the upper bound: '
              f'{int(s.n_at_upper.sum())} of {int(s.n.sum())}. Cells without a fit of the main model (IPS, V3AB, VO) '
              f'are left out.')
    save(fig, 'figS_item_weight_n28', legend)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', default=TABLE)
    ap.add_argument('--exclude-subjects', type=int, nargs='*', default=[1, 2])
    a = ap.parse_args()
    main(a.table, a.exclude_subjects)
