"""Supplementary Fig. S8 (simplified): fitted width of the sustained gain field per area, n = 28.

Reads saved outputs only (no fitting):

- ``notes/data/field_width_stats_u18_2026-12-09/cells.tsv``: one row per participant × area × field, from
  ``field_width_stats.py collect`` on ``derivatives/field_widths_zs_lm_2026-11-14`` (``fit_width_profiles`` on the
  main joint fit: DoG pRFs, zero-sum sustained field, m5_TDS_dS_zs). Columns used: ``field == 'sustained'``,
  ``fwhm`` (2.355 σ), ``bound`` (``low`` σ = 0.5°, ``high`` σ = 8°), ``at_bound``. sub-01 and sub-02 are not in it.
- ``notes/data/field_width_stats_u18_2026-12-09/bayes_log2_fwhm.tsv``: the hierarchical model of the widths
  (``field_width_stats.py bayes``), ``field == 'sustained'``, ``variant == 'with SE'`` (each fit weighted by its
  leave-one-run-out jackknife SE), rows ``level == 'area'`` and ``level == 'overall'``; log2 FWHM, back-transformed.

Writes ``notes/figures/paper_2026-11/figS_width_sustained_n28.{pdf,png,md}`` and
``notes/data/figS_width_sustained_n28.tsv`` (the plotted numbers).

    python -m retsupp.visualize.paper.figS_width_sustained
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retsupp.visualize.paper.paper_style import (FG, HP, MUTED, ROI_COLORS, ROI_ORDER, ROI_X, SINGLE, offset_spines,
                                                 roi_axis, save)

SRC = Path('notes/data/field_width_stats_u18_2026-12-09')
CELLS, BAYES = SRC / 'cells.tsv', SRC / 'bayes_log2_fwhm.tsv'
TABLE = Path('notes/data/figS_width_sustained_n28.tsv')
FWHM = 2 * np.sqrt(2 * np.log(2))
LO_B, HI_B = 0.5 * FWHM, 8.0 * FWHM
HP_SPACING = 4 * np.sqrt(2)          # distance between neighbouring ring positions (4° eccentricity, 90° apart)
ALL_X = -1.6                         # x of the all-areas estimate, left of the divider
NAME = 'figS_width_sustained_n28'
LABEL_PAD = 2.3                      # empty x room right of TO for the line labels


def load():
    c = pd.read_csv(CELLS, sep='\t')
    c = c[c.field == 'sustained']
    assert sorted(c.subject.unique()) == list(range(3, 31)), sorted(c.subject.unique())
    b = pd.read_csv(BAYES, sep='\t')
    b = b[(b.field == 'sustained') & (b.variant == 'with SE')]
    return c, b


def table(c, b):
    rows = []
    for roi in ROI_ORDER:
        x = c[c.roi == roi]
        r = b[(b.level == 'area') & (b.unit == roi)].iloc[0]
        rows.append(dict(unit=roi, n=len(x), median_fwhm=x.fwhm.median(), post_mean_fwhm=2 ** r['mean'],
                         hdi_lo_fwhm=2 ** r.hdi_lo, hdi_hi_fwhm=2 ** r.hdi_hi,
                         n_low_bound=int((x.bound == 'low').sum()), n_high_bound=int((x.bound == 'high').sum())))
    r = b[(b.level == 'overall') & (b.unit == 'all')].iloc[0]
    rows.insert(0, dict(unit='All areas', n=len(c), median_fwhm=c.fwhm.median(), post_mean_fwhm=2 ** r['mean'],
                        hdi_lo_fwhm=2 ** r.hdi_lo, hdi_hi_fwhm=2 ** r.hdi_hi,
                        n_low_bound=int((c.bound == 'low').sum()), n_high_bound=int((c.bound == 'high').sum())))
    t = pd.DataFrame(rows)
    t['n_participants'] = [c.subject.nunique()] + [c[c.roi == r].subject.nunique() for r in ROI_ORDER]
    t['source_cells'] = str(CELLS)
    t['source_posterior'] = f"{BAYES} (field sustained, variant 'with SE', level {'overall'}/'area')"
    return t


def figure(c, t):
    fig, ax = plt.subplots(figsize=(SINGLE, 2.5))
    fig.subplots_adjust(left=.14, right=.97, top=.95, bottom=.24)
    rng = np.random.default_rng(1)
    for roi in ROI_ORDER:
        x0, x = ROI_X[roi], c[c.roi == roi]
        jit = x0 + rng.uniform(-.24, .24, len(x))
        col = ROI_COLORS[roi]
        free = ~x.at_bound.to_numpy()
        y = np.where(x.bound == 'low', LO_B, np.where(x.bound == 'high', HI_B, x.fwhm))
        ax.scatter(jit[free], y[free], s=7, color=col, alpha=.6, lw=0, zorder=2)
        ax.scatter(jit[~free], y[~free], s=9, facecolor='none', edgecolor=col, lw=.6, alpha=.85, zorder=2)
        r = t[t.unit == roi].iloc[0]
        ax.plot([x0 - .3, x0 + .3], [r.median_fwhm] * 2, color='k', lw=1.4, zorder=3, solid_capstyle='butt')
        ax.errorbar(x0 + .4, r.post_mean_fwhm, yerr=[[r.post_mean_fwhm - r.hdi_lo_fwhm], [r.hdi_hi_fwhm - r.post_mean_fwhm]],
                    fmt='D', ms=3.2, color='k', mfc='w', mew=.8, lw=.9, capsize=0, zorder=4)
    r = t[t.unit == 'All areas'].iloc[0]
    ax.errorbar(ALL_X, r.post_mean_fwhm, yerr=[[r.post_mean_fwhm - r.hdi_lo_fwhm], [r.hdi_hi_fwhm - r.post_mean_fwhm]],
                fmt='D', ms=4.5, color='k', mfc='w', mew=.9, lw=1.3, capsize=0, zorder=4)
    xmax = ROI_X[ROI_ORDER[-1]] + .6 + LABEL_PAD
    for yb in (LO_B, HI_B):
        ax.axhline(yb, color='.6', lw=.6, ls=':', zorder=1)
    ax.axhline(HP_SPACING, color=HP, lw=.8, ls='--', zorder=1)
    ax.set_yscale('log')
    ax.set_ylim(1.0, 26)
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(['1', '2', '5', '10', '20'], fontsize=6.5)
    ax.minorticks_off()
    ax.set_ylabel('Sustained field width, FWHM (°)', fontsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    offset_spines(ax)
    roi_axis(ax, rotate=False, fontsize=6, right_pad=LABEL_PAD)
    ax.set_xlim(ALL_X - .6, xmax)
    ax.axvline(-.85, color='.85', lw=.6, zorder=0)
    ticks = [ALL_X] + [ROI_X[r] for r in ROI_ORDER]
    ax.set_xticks(ticks)
    ax.set_xticklabels(['All'] + ROI_ORDER, fontsize=6)
    ax.get_xticklabels()[0].set_fontweight('bold')
    # line labels in an empty strip right of TO, so they cannot touch any data
    xl = ROI_X[ROI_ORDER[-1]] + .75
    ax.text(xl, HP_SPACING, 'Neighboring\npossible HP\nlocations', color=HP, fontsize=5.5, ha='left', va='center',
            linespacing=.95, zorder=5, bbox=dict(fc='w', ec='none', pad=.6))
    ax.text(xl, HI_B, 'Bound', color='.45', fontsize=5.5, ha='left', va='center', bbox=dict(fc='w', ec='none', pad=.6))
    ax.text(xl, LO_B, 'Bound', color='.45', fontsize=5.5, ha='left', va='center', bbox=dict(fc='w', ec='none', pad=.6))
    return fig


LEGEND = """**Supplementary Figure S8. Width of the sustained gain field.** Fitted width (FWHM) of the sustained field
per area in the main model (DoG pRFs, zero-sum sustained field, pRFs and gain fields fitted jointly); n = 28, 21 to 28
participants per area. Dots, participants; open circles, fits that ended on a bound of the fit (σ = 0.5° or
8°, dotted lines), drawn at the bound. Black bars, median over participants. Diamonds and bars, posterior mean and
95% HDI per area from a hierarchical model of log2 FWHM in which each fit is weighted by its leave-one-run-out
jackknife SE; left of the divider, the estimate over all areas. Dashed line, 5.7°, the distance between neighboring
possible HP locations (log axis)."""


def main():
    c, b = load()
    t = table(c, b)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE, sep='\t', index=False, float_format='%.3f')
    print(t.drop(columns=['source_cells', 'source_posterior']).round(2).to_string(index=False))
    fig = figure(c, t)
    save(fig, NAME, LEGEND)
    print(len(LEGEND.split()), 'words in the legend')


if __name__ == '__main__':
    main()
