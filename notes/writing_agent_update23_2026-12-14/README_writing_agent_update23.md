# Writing-agent update 23 (2026-12-14): the item weight

Rules as before: n = 28 (sub-01 and sub-02 left out), paths relative to the repository root (branch `paper-plan-2026-11`).

## 1. Methods correction: the item weight has an upper bound too

The bounds sentence currently reads "item weight ≥ 0.05". The fit also caps it at 50
(`retsupp/modeling/fit_cv_ladder_nested.py`, line 303: `(ZS_ITEM_MIN, 50.0)`, with `ZS_ITEM_MIN = 0.05`), and 17 of the
241 participant × area cells reach that cap. Suggested wording:

> Bounds kept the drive non-negative (g_HP between −1 and 3, g_LP ≥ −1, transient gains between −1 and 5, item weight
> between 0.05 and 50, field widths σ between 0.5° and 8°).

## 2. What the item weight is

One parameter per participant and area, shared by all voxels: it scales the drive of the search items relative to the
bar (1 = an item drives a pRF as much as the bar at the same contrast). Main model only (DoG pRFs, zero-sum sustained
field, `m5_TDS_dS_zs`, pRFs and gain fields fitted jointly). Source: `notes/data/gain_field_parameters_zs_lm_2026-11-13.tsv`,
column `item_scale`, `family == 'dog'`, `model == 'm5_TDS_dS_zs'`.

## 3. Results

Per area: median [bootstrapped 95% CI, 10000 resamples, seed 0], participants above 1, Wilcoxon signed-rank test of
log(item weight) against 0 (i.e. weight against 1), and cells at the lower (0.05) / upper (50) bound.

| Area | n | Median [95% CI] | > 1 | p (vs 1) | Lower / upper bound |
|---|---|---|---|---|---|
| V1 | 28 | 1.23 [0.86, 1.69] | 16/28 | .51 | 1 / 0 |
| V2 | 28 | 1.90 [1.21, 2.79] | 20/28 | .002 | 0 / 0 |
| V3 | 28 | 2.53 [1.68, 3.42] | 21/28 | .001 | 1 / 0 |
| V3AB | 27 | 6.71 [5.22, 10.94] | 24/27 | .003 | 3 / 1 |
| IPS | 25 | 23.3 [3.5, 50.0] | 19/25 | .003 | 5 / 8 |
| hV4 | 28 | 3.16 [1.49, 5.34] | 24/28 | .001 | 2 / 1 |
| VO | 21 | 5.86 [2.12, 9.01] | 19/21 | .003 | 2 / 3 |
| LO | 28 | 4.16 [1.58, 11.25] | 22/28 | .018 | 4 / 2 |
| TO | 28 | 1.85 [0.40, 17.36] | 18/28 | .24 | 8 / 2 |

All cells: 241; 26 at the lower bound, 17 at the upper bound. The p values are uncorrected (no BH computed for this
parameter); do not call them significant after correction without asking.

V3AB, IPS and VO have fewer than 28 participants because the main model has no fit for some participants in those
areas (the same cells are missing in every main-model table).

Reading, for the text:
- In V1 the items drive pRFs about as much as the bar (median 1.2, not different from 1). From V2 on the weight is above
  1 and grows along the hierarchy: about 2–3 in V2 and V3, 3–6 in hV4, VO and LO, about 7 in V3AB.
- In the higher areas the estimates spread over orders of magnitude and pile up at the bounds (IPS: 8 of 25 at the upper
  bound, so its median of 23 mostly reflects the bound; TO: 8 of 28 at the lower bound). There the item weight is poorly
  identified per participant. A plausible reason, to be given as such and not as a finding: the transient gains
  multiply the item drive, so the two trade off.
- Summarise across areas with medians, not means (the mean is pulled up by the upper bound).

Suggested sentence (Results or Methods, wherever the fitted model is described):

> The fitted item weight was close to the bar's in V1 (median 1.2× [0.9, 1.7]) and larger in higher areas (V2 1.9×,
> V3 2.5×, hV4 3.2×, LO 4.2×, VO 5.9×, V3AB 6.7×), where it was also less well constrained per participant
> (Supplementary Fig. figS_item_weight_n28).

## 4. Figure

`notes/figures/paper_2026-11/figS_item_weight_n28.{pdf,png,md}` (legend in the `.md`), single column. Script
`retsupp/visualize/paper/figS_item_weight.py`; per-area table `notes/data/item_weight_summary_n28.tsv`.

Legend draft: **Item weight per area** (main gain-field model: DoG pRFs, zero-sum sustained field, pRFs and gain fields
fitted jointly; n = 28). The item weight scales the drive of the search items relative to the bar (1, dashed: an item
drives a pRF as much as the bar). Dots are participants (log axis; solid lines the fit bounds 0.05 and 50), diamonds the
median and bars its bootstrapped 95% CI (10000 resamples). Cells without a fit of the main model (V3AB, IPS, VO) are
left out.

## 5. Where the item weight already appears

As a control in the partial correlations between the gains (update 21 §d, update 22): target vs distractor gain
+.49 within areas with the item weight partialled out (update 21), +.53 → +.52 after the seed fix (update 22). Nothing
there changes.

---

# Cross-run reliability: what the code computes

Read from the code on branch `paper-plan-2026-11` (2026-12-14); no analysis was changed. Line numbers refer to that
state.

## Summary: the text's one term covers two different statistics

| | A. Leave-one-run-out R² ("reliability > 0") | B. Leave-one-run-out correlation with a shift null ("r above 0.2 / 0.1") |
|---|---|---|
| Code | `retsupp/modeling/cv/prf_cv_reliability.py`, `reliability()`, lines 35–46 | `retsupp/modeling/cv/voxel_reliability_null.py`, `reliability_null()`, lines 62–83 |
| Signal | cleaned BOLD (`derivatives/cleaned/.../desc-cleaned_run-N_bold.nii.gz`, lines 66–74), first 258 volumes (`T_RUN = 258`, line 32) | the same cleaned BOLD, first 258 volumes (lines 45, 100–102, 140–143) |
| Units of the signal | percent signal change: `preprocess/clean.py` line 71 (`standardize='psc'`), after confound regression | same |
| Runs compared | each run against the mean of the other runs in the set (leave one run out), line 42 | each run against the mean of the other runs (line 72) |
| Statistic | R² pooled over runs: 1 − Σ_runs SSE / Σ_runs SST, where SSE is the squared error of the other-runs mean and SST the run's variance around its own mean (lines 39–46). Not a correlation; can be negative | Pearson r per run (z-scored product mean, lines 62–64, 76–78), averaged over runs (line 79). No Fisher z |
| Correction | none (no Spearman-Brown in either) | none; plus a null: each run's other-runs mean circularly shifted by 30–227 TRs (`SHIFT_RANGE = (30, 228)`, integers in [30, 228), line 47), 100 shift sets (`N_NULL = 100`, line 46), p = (#null ≥ r + 1) / 101 (lines 107, 148) |
| Same bar sequence | assumed, not checked: docstring line 5 ("the bar sequence is the same in every run") | assumed, not checked: docstring line 3 |

## Where each is used, and which runs

1. **pRF model comparison (m0..m6):** statistic A per fold on that fold's training runs.
   `prf_cv_reliability.py` line 78 (`train = runs of the other folds`), line 80; selection `reliability > 0` in
   `retsupp/modeling/cv/aggregate_prf_cv_roi.py` lines 5–8 and 33. Held-out runs excluded (docstring lines 4–7, code
   line 78).
2. **Gain-field fits (main model, root `..._maxsd20_reliable_roihrf_zs_lm`):** statistic A **averaged over the three
   folds** (`groupby('voxel_index').reliability.mean()`), kept if > 0: `retsupp/modeling/fit_cv_ladder_nested.py`
   lines 856–864 (`--reliable-only`). The gain fields are fitted on all runs (`cv_scheme: "full"`, no held-out runs, in
   the fit's `*_meta.json`), so "in the training runs" does not apply here; each fold value uses two thirds of the runs,
   and the average involves every run.
   **This is not the whole selection.** Before the reliability step the same function selects ROI voxels with
   `p_signal > 0.5` from the whole-brain DoG pRF fit (model 4) and keeps the top 500 by that fit's r²
   (`fit_cv_ladder_nested.py` lines 843–846, defaults `max_voxels=500, p_signal_thr=0.5` on line 775;
   `retsupp/modeling/fit_af_prf_cv_v2.py` lines 346–372), then drops voxels with BOLD SD > 20 (lines 848–855; root
   suffix `_maxsd20`). The main fit's meta file confirms `"selector": "psignal"`, `"p_signal_thr": 0.5`,
   `"max_voxels": 500` (e.g. `derivatives/af_prf_cv_ladder_nested_full_bounded_maxsd20_reliable_roihrf_zs_lm/m5_TDS_dS_zs/sub-20/sub-20_roi-V1_meta.json`).
   If the Methods say only "a positive cross-run reliability", they omit the p_signal criterion and the 500 cap.
3. **Decoding (main):** statistic A for the fold that held the decoded run out, on that fold's training runs:
   `retsupp/decode/decode_final.py` lines 264–266 (reads `prf_cv_roi_reliability/.../fold-{fold}`), selection
   `reliability > 0`, BOLD SD ≤ 20 (`sd_train`), at most 2000 voxels, highest reliability first (lines 122–134;
   defaults `--max-voxels 2000`, `--max-bold-sd 20.`, lines 351–352). Held-out runs excluded: the fold file is computed
   without that fold's runs (`prf_cv_reliability.py` line 78).
4. **Decoding, looser selections (r > 0.2, r > 0.1):** statistic B per fold on training runs only
   (`voxel_reliability_null.py --folds`, `main_folds`, lines 125–157; `train` on line 145), selection r > R and
   p ≤ .01 and SD ≤ 20, cap 2000, highest r first (`decode_final.py` lines 137–149; `--max-p` default .01, line 362;
   `retsupp/decode/slurm_jobs/decode_final_relnull.sh` lines 11–12, 27). Held-out runs excluded (docstring lines 20–22).
5. **Gain fields, looser selections (`_relnull_r0.1`, `_relnull_r0.2` roots):** statistic B on **all runs of both
   sessions** (`voxel_reliability_null.py` `main`, lines 97–107), r > R and p ≤ .01 (`fit_cv_ladder_nested.py`
   `select_from_table`, lines 742–757; `--max-p` default 0.01, line 1604). This **replaces** the p_signal criterion and
   the 500 cap (docstring lines 100–102), so the looser gain-field selections differ from the main one in more than the
   threshold.
6. Figures that show example voxels or time courses use statistic A averaged over folds, > 0 (e.g.
   `retsupp/visualize/paper/fig3_example_voxels.py` lines 3, 56–57).

Fold construction (for 1, 3, 4): `retsupp/modeling/cv/fit_prf_cv.py` `make_fold_assignments`, lines 61–76: runs grouped
by HP condition, within a condition sorted by (session, run), the i-th run to fold i mod 3.

## Thresholds actually applied

| Threshold | Statistic | Where set |
|---|---|---|
| > 0 | A | `aggregate_prf_cv_roi.py` line 33; `fit_cv_ladder_nested.py` line 862; `decode_final.py` line 128 |
| > 0.1, > 0.2 (and p ≤ .01) | B | command line: `MIN_R` in `decode_final_relnull.sh` (line 27) and `fit_cv_ladder_nested.sh` (line 116); `--max-p` default .01 (`decode_final.py` line 362, `fit_cv_ladder_nested.py` line 1604) |

Which supplementary item (Fig. S6, the decoding-selection figure, Fig. S15, Table S1) shows which of rows 4 and 5 could
not be settled from the code alone (figure numbers are not in the scripts): check against the figure scripts named in
`PAPER_REPRODUCTION.md` before writing the legends.

## Draft definition (Methods, after "Unless stated otherwise, analyses use voxels with a positive cross-run reliability")

> (the share of each run's time course variance predicted by the mean time course of the other runs, pooled over runs;
> the bar sequence was identical in every run).

(31 words.) For the supplement, the looser selections need their own sentence because they use a different statistic:

> Looser selections used the correlation between each run and the mean of the other runs, averaged over runs, above
> 0.2 or 0.1 and above 99% of a null from circularly shifted time courses.

(34 words. "Above 99% of a null" paraphrases p ≤ .01 with 100 shifts; say "p ≤ .01 against 100 circular shifts" if
precision is preferred.)

Ambiguities to settle before writing:
- For the gain-field fits the main selection is p_signal > 0.5, top 500 by r², SD ≤ 20 and then reliability > 0
  (item 2). Whether the Methods should describe the p_signal step is a decision for the author.
- "Identical bar sequence" is stated in the code's docstrings, not verified by these scripts.
