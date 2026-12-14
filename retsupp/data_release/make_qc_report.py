"""Assemble the defacing QC into one local HTML page (+ montages) for visual review.

Run locally after syncing WORK/qc (PNGs, TSVs, *_renders.npz; no images) from the cluster:
    rsync -a --include='*/' --include='*.png' --include='*.tsv' --include='*.npz' \\
        --exclude='*' sciencecluster:/shares/zne.uzh/gdehol/ds-retsupp-openneuro-work/qc/ <local_qc_dir>/
    python -m retsupp.data_release.make_qc_report <local_qc_dir>
Writes <local_qc_dir>/index.html, montage_<suffix>.png and qc_approved_template.tsv.
The page shows participants' defaced heads: keep it local (outside the repo), never
publish or commit it.

Approval: after looking at every image, copy qc_approved_template.tsv to
<WORK>/qc/qc_approved.tsv on the cluster with approved=yes/no, approver and date per row.
"""
import argparse
import glob
import html
import os.path as op

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def montage(qc_dir, qc, suffix):
    sub = qc[qc['suffix'] == suffix]
    n, cols = len(sub), 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 2 * 1.6, rows * 1.9), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for i, (_, r) in enumerate(sub.iterrows()):
        npz = op.join(qc_dir, f'sub-{r["subject"]}', op.basename(r['file']).replace('.nii.gz', '_renders.npz'))
        d = np.load(npz)
        for j, key in enumerate(('front', 'side')):
            ax = axes.ravel()[i * 2 + j]
            ax.imshow(d[key].T, origin='lower', cmap='gray', vmin=0, vmax=1)
            ax.set_title(f'sub-{r["subject"]} {r["session"]} {key}', fontsize=6)
    fig.tight_layout()
    out = op.join(qc_dir, f'montage_{suffix}.png')
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return op.basename(out)


def main(qc_dir):
    qc = pd.concat([pd.read_csv(f, sep='\t', dtype={'subject': str})
                    for f in sorted(glob.glob(op.join(qc_dir, 'sub-*_deface.tsv')))], ignore_index=True)
    qc['flag'] = ''
    qc.loc[qc['brain_voxels_removed'] > 0, 'flag'] += 'BRAIN CLIPPED; '
    qc.loc[qc['dilated_brain_voxels_removed'] > 0, 'flag'] += 'removal within 3 voxels of brain; '
    qc.loc[qc['frac_head_voxels_removed'] < 0.02, 'flag'] += 'almost nothing removed; '
    qc.loc[qc['frac_head_voxels_removed'] > 0.35, 'flag'] += 'over 35% of head removed; '
    r_used = np.where(qc['mapping'] == 'image headers', qc['r_header'], qc['r_flirt'])
    qc.loc[r_used < 0.5, 'flag'] += 'mapping r < 0.5; '
    montages = [montage(qc_dir, qc, s) for s in qc['suffix'].unique()]

    parts = ['<html><head><meta charset="utf-8"><title>Defacing QC</title><style>'
             'body{font-family:sans-serif;margin:16px} img{max-width:100%;display:block;margin:4px 0 14px}'
             'table{border-collapse:collapse;font-size:11px} td,th{border:1px solid #ccc;padding:2px 6px}'
             '.flag{color:#b00;font-weight:bold}</style></head><body>',
             f'<h1>Defacing QC</h1><p>{len(qc)} defaced anatomicals of {qc["subject"].nunique()} participants.</p>',
             '<p>For every image check: no recognisable face in the frontal and lateral depth renders '
             '(nose, lips, eyes, chin gone); the red region on the mid-sagittal and axial slices stays '
             'in front of / below the brain (cyan); no frontal or temporal pole clipped.</p>',
             '<h2>Flagged</h2>']
    flagged = qc[qc['flag'] != '']
    cols = ['file', 'mapping', 'r_header', 'r_flirt', 'frac_head_voxels_removed', 'brain_voxels_removed',
            'dilated_brain_voxels_removed', 'flag']
    parts.append(flagged[cols].to_html(index=False, float_format='%.3f') if len(flagged) else '<p>None</p>')
    parts.append('<h2>Montages</h2>' + ''.join(f'<h3>{m}</h3><img src="{m}">' for m in montages))
    parts.append('<h2>All metrics</h2>' + qc[cols].to_html(index=False, float_format='%.3f'))
    for _, r in qc.iterrows():
        png = op.join(f'sub-{r["subject"]}', op.basename(r['file']).replace('.nii.gz', '.png'))
        cls = ' class="flag"' if r['flag'] else ''
        parts.append(f'<h3 id="{html.escape(op.basename(r["file"]))}">{html.escape(r["file"])}</h3>'
                     f'<div{cls}>{html.escape(str(r["mapping"]))}; removed '
                     f'{r["frac_head_voxels_removed"]:.1%} of head voxels; brain voxels removed: '
                     f'{r["brain_voxels_removed"]} {html.escape(r["flag"])}</div><img loading="lazy" src="{png}">')
    parts.append('</body></html>')
    out = op.join(qc_dir, 'index.html')
    with open(out, 'w') as f:
        f.write('\n'.join(parts))
    qc[['file']].assign(approved='', approver='', date='', note='').to_csv(
        op.join(qc_dir, 'qc_approved_template.tsv'), sep='\t', index=False)
    print(out)
    print(flagged[['file', 'flag']].to_string() if len(flagged) else 'no flagged images')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('qc_dir')
    main(parser.parse_args().qc_dir)
