"""Deface every raw anatomical of one subject (into WORK; promote_approved.py moves the
approved ones to TARGET).

Inputs (WORK/undefaced/raw, header-cleaned copies made by stage_anat.py, never uploaded):
MP2RAGE UNI (*_T1w), inv-1, inv-2 and T2w, in one or two sessions, 0.7 x 0.7 x 0.85 mm.

1. One face mask per subject, defined on fMRIPrep's desc-preproc_T1w (conformed,
   bias-corrected; registers more robustly than the raw images): the pydeface template
   + facemask registered with FSL FLIRT (mutual information, as pydeface does), every
   voxel the interpolated mask touches (< 0.99) removed, extended SHIFT_UP_MM upward
   outside a BRAIN_MARGIN_MM margin around fMRIPrep's brain mask (the template mask
   alone leaves the brow ridge and upper orbits; retinonumeral v2).
2. The raw images are grouped by grid (session, shape, affine): the MP2RAGE UNI and its
   inversions share one grid. One image per group (T1w > inv-2 > inv-1 > T2w) is mapped
   to the fMRIPrep space, the rest reuse its mapping:
   - via the image headers (valid for the session fMRIPrep's T1w came from: the conform
     step only reorients/resamples), or
   - via a rigid FLIRT registration (6 dof, mutual information) of the raw image to the
     fMRIPrep T1w (or to fMRIPrep's T2w for a T2w, same modality, same grid), needed for
     the other session.
   Both are scored by the correlation of the resampled reference with the raw image in
   the head; the header mapping is used if r >= 0.5 and not clearly worse than FLIRT.
3. The removal mask is carried into each raw grid (trilinear; voxels outside the
   fMRIPrep grid count as removed, cval = 1), applied at the stored-voxel level (voxels
   set to 0 in the file's own datatype; header + all other voxels byte-for-byte) and
   verified. fMRIPrep's brain mask goes the same way for the clipping check.
4. QC: brain voxels removed (raw grid; also with the brain mask dilated by 3 voxels),
   fraction of the head removed, and a PNG per image: frontal and lateral depth renders,
   mid-sagittal and axial slices with the removed region (red) and the brain (cyan).

Existing masks in WORK/deface_masks are reused (so a re-run reproduces the reviewed image).

Outputs: WORK/defaced/<release path>, WORK/deface_masks/, WORK/qc/sub-XX_deface.tsv,
WORK/qc/sub-XX/*.png + *_renders.npz. Nothing is written to TARGET.

Usage: python -m retsupp.data_release.deface_subject 03
"""
import argparse
import glob
import json
import os
import os.path as op
import shutil
import subprocess
import tempfile
from importlib.resources import files

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from retsupp.data_release.release import (ANAT_SUFFIXES, SOURCE, WORK, anat_release_name,
                                          anat_sources, copy_nifti_clean_header, get_subjects,
                                          makedirs_for, verify_same_image)

TEMPLATE = str(files('pydeface').joinpath('data/mean_reg2mean.nii.gz'))
FACEMASK = str(files('pydeface').joinpath('data/facemask.nii.gz'))
MASK_THRESHOLD = 0.99
SHIFT_UP_MM = float(os.environ.get('RS_DEFACE_SHIFT_UP_MM', 15))
BRAIN_MARGIN_MM = 5.0
MASK_VERSION = 'v3'
# A grid mapping must correlate this well with its same-contrast target (sub-03: 0.92-0.96);
# the header mapping is preferred unless FLIRT is clearly better.
R_MIN = 0.85
# Plausible fraction of the head (fMRIPrep T1w) covered by the template face mask (successful
# registrations: 0.04-0.13; failed ones < 0.025 or into the brain).
FRAC_HEAD_RANGE = (0.03, 0.35)

# sub-04: the released ses-1 *_T1w is a re-made image on the T2w grid (fMRIPrep used it);
# the original UNI image, on the grid of the two inversions, is kept as *.bak.gz. It is not
# released; it only maps the inversion grid to fMRIPrep space (same contrast as fMRIPrep's T1w).
BRIDGE_UNI = {('04', 'ses-1'): 'sub-04/ses-1/anat/sub-04_ses-1_T1w.nii.gz.bak.gz'}


def method_description(mapping):
    return (f'pydeface template face mask registered with FSL FLIRT (mutual information; with or without weighting out zero voxels, whichever fitted better) to the '
            f'fMRIPrep 25.2.3 T1w (mask < {MASK_THRESHOLD} removed), extended {SHIFT_UP_MM:g} mm upward '
            f'outside a {BRAIN_MARGIN_MM:g}-mm margin around the fMRIPrep brain mask, carried into the '
            f'raw grid via {mapping}; voxels set to 0 at the stored-voxel level, all other voxels '
            f'byte-identical; visually QC-approved')


def run(cmd):
    print(' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- geometry helpers

def fsl_scaled_vox(img):
    """Voxel -> FSL scaled-voxel coordinates (x flipped for a neurological-handed affine)."""
    shape, zooms = img.shape[:3], img.header.get_zooms()[:3]
    S = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
    if np.linalg.det(img.affine[:3, :3]) > 0:
        S[0, 0] = -zooms[0]
        S[0, 3] = (shape[0] - 1) * zooms[0]
    return S


def resample(data, vox2vox, shape, order, cval=0.0):
    """Sample `data` (reference grid) at reference voxel = vox2vox @ target voxel."""
    return ndimage.affine_transform(np.asarray(data, dtype=np.float32), vox2vox[:3, :3], vox2vox[:3, 3],
                                    output_shape=shape, order=order, mode='constant', cval=cval,
                                    prefilter=False)


def head_mask(data):
    return data > np.percentile(data[data > 0], 20)


def corr_in_head(ref_img, vox2vox, img):
    raw = np.asanyarray(img.dataobj).astype(np.float32)
    ref_in = resample(np.asanyarray(ref_img.dataobj), vox2vox, img.shape[:3], order=1, cval=np.nan)
    m = head_mask(raw) & np.isfinite(ref_in)
    return float(np.corrcoef(ref_in[m], raw[m])[0, 1])


def nonzero_mask(fn, tmpdir):
    """Optional FLIRT weight: the non-zero voxels of `fn`. fMRIPrep's sub-04 T1w has zero-filled
    corner wedges (resampled image) whose hard edges pulled the template registration into the
    frontal lobe; weighting them out fixed it. In other subjects the same weight broke the
    registrations, so both variants are run and scored (FLIRT_WEIGHTS)."""
    out = op.join(tmpdir, op.basename(fn).replace('.nii.gz', '') + '_nonzero.nii.gz')
    if not op.exists(out):
        # fslmaths keeps the reference's header (a mask written by nibabel with only the affine gave
        # FLIRT a broken weighting: almost no face removed)
        run(['fslmaths', fn, '-abs', '-bin', out])
    return out


FLIRT_WEIGHTS = ('none', 'nonzero')


def weight_args(weight, ref_fn, tmpdir):
    return ['-refweight', nonzero_mask(ref_fn, tmpdir)] if weight == 'nonzero' else []


# Rigid-registration variants: (extra flirt arguments, cost). FLIRT's default search ignores the
# image positions and failed for several session-2 T2w images (r 0.33-0.48); starting from the
# scanner coordinates (-usesqform) helps, and normalised correlation suits the T2w -> fMRIPrep T2w
# case (the same acquisition, resampled). The best variant is then refined without the search.
RIGID_VARIANTS = {'none': ([], 'mutualinfo'), 'nonzero': (None, 'mutualinfo'),
                  'sqform': (['-usesqform'], 'mutualinfo'),
                  'sqform_nosearch': (['-usesqform', '-nosearch'], 'mutualinfo'),
                  'sqform_normcorr': (['-usesqform'], 'normcorr'),
                  'normcorr': ([], 'normcorr')}


def flirt_vox2vox(moving_fn, ref_fn, tmpdir, tag):
    """Rigid FLIRT moving -> ref (6 dof) in each of RIGID_VARIANTS, then the best refined from its
    own result (-init, -nosearch, normcorr and mutual information); the result whose resampled ref
    correlates best with the moving image in its head wins. Returns raw-voxel(moving) ->
    voxel(ref), the .mat, r and the variant."""
    mov, ref = nib.load(moving_fn), nib.load(ref_fn)
    best = None

    def score(name, args, cost):
        nonlocal best
        mat = op.join(tmpdir, f'{tag}_{name}.mat')
        run(['flirt', '-in', moving_fn, '-ref', ref_fn, *args, '-omat', mat, '-dof', '6', '-cost', cost])
        v2v = np.linalg.inv(fsl_scaled_vox(ref)) @ np.loadtxt(mat) @ fsl_scaled_vox(mov)
        r = corr_in_head(ref, v2v, mov)
        print(f'  rigid {tag} {name}: r={r:.3f}', flush=True)
        if best is None or r > best[2]:
            best = (v2v, mat, r, name)

    for name, (extra, cost) in RIGID_VARIANTS.items():
        score(name, weight_args('nonzero', ref_fn, tmpdir) if extra is None else extra, cost)
    start = best
    for cost in ('normcorr', 'mutualinfo'):
        score(f'{start[3]}+refine_{cost}', ['-init', start[1], '-nosearch'], cost)
    return best


def freesurfer_vox2vox(subject, raw_img, ref):
    """raw-voxel -> fMRIPrep-T1w-voxel from FreeSurfer's own registration of this raw image
    (recon-all -T2pial: bbregister of mri/orig/T2raw.mgz to orig.mgz, mri/transforms/T2raw.lta),
    or None if no FreeSurfer subject has a T2raw.mgz on the raw image's grid. orig.mgz and the
    fMRIPrep T1w share world space (fMRIPrep's fsnative -> T1w transform is checked to be identity)."""
    fs = op.join(SOURCE, 'derivatives', 'fmriprep', 'sourcedata', 'freesurfer')
    for d in (op.join(fs, f'sub-{subject}_ses-1'), op.join(fs, f'sub-{subject}')):
        lta_fn, t2raw_fn = op.join(d, 'mri', 'transforms', 'T2raw.lta'), op.join(d, 'mri', 'orig', 'T2raw.mgz')
        if not (op.exists(lta_fn) and op.exists(t2raw_fn)):
            continue
        t2raw = nib.load(t2raw_fn)
        if t2raw.shape != raw_img.shape[:3] or not np.allclose(t2raw.affine, raw_img.affine, atol=1e-3):
            continue
        text = open(lta_fn).read()
        assert 'LINEAR_VOX_TO_VOX' in text, lta_fn
        lines = text.splitlines()
        i = next(k for k, l in enumerate(lines) if l.strip() == '1 4 4')
        lta = np.array([[float(x) for x in lines[i + 1 + j].split()] for j in range(4)])
        xfm = glob.glob(op.join(SOURCE, 'derivatives', 'fmriprep', f'sub-{subject}', '**', 'anat',
                                '*_from-fsnative_to-T1w_mode-image_xfm.txt'), recursive=True)
        assert len(xfm) == 1, xfm
        par = np.array([float(x) for x in next(l for l in open(xfm[0]) if l.startswith('Parameters:')).split()[1:]])
        assert np.allclose(par[:9], np.eye(3).ravel(), atol=1e-3) and np.abs(par[9:]).max() < 0.1, (xfm[0], par)
        return np.linalg.inv(ref.affine) @ nib.load(op.join(d, 'mri', 'orig.mgz')).affine @ lta, lta_fn
    return None


# ---------------------------------------------------------------- face mask in fMRIPrep space

def fmriprep_anat(subject, desc_suffix, single=True):
    found = sorted(f for f in glob.glob(op.join(SOURCE, 'derivatives', 'fmriprep', f'sub-{subject}', '**', 'anat',
                                                f'sub-{subject}*_desc-{desc_suffix}.nii.gz'), recursive=True)
                   if '_space-' not in op.basename(f))
    if not single:
        return found
    assert len(found) <= 1, found
    return found[0] if found else None


def extend_upward(removed, img, brain, shift_mm=SHIFT_UP_MM, margin_mm=BRAIN_MARGIN_MM):
    """removed | (removed shifted superiorly by shift_mm, outside brain dilated by margin_mm)."""
    codes = nib.aff2axcodes(img.affine)
    ax = next(i for i, c in enumerate(codes) if c in 'SI')
    n = int(round(shift_mm / float(img.header.get_zooms()[ax])))
    up = np.zeros_like(removed)
    src, dst = [slice(None)] * 3, [slice(None)] * 3
    if codes[ax] == 'S':
        src[ax], dst[ax] = slice(0, removed.shape[ax] - n), slice(n, None)
    else:
        src[ax], dst[ax] = slice(n, None), slice(0, removed.shape[ax] - n)
    up[tuple(dst)] = removed[tuple(src)]
    ball = int(round(margin_mm / min(img.header.get_zooms()[:3])))
    struct = ndimage.iterate_structure(ndimage.generate_binary_structure(3, 1), ball)
    return removed | (up & ~ndimage.binary_dilation(brain, structure=struct))


def ref_removal_mask(subject, ref_fn, brain, tmpdir):
    """Face-removal mask on the fMRIPrep T1w grid (cached in WORK/deface_masks)."""
    out = op.join(WORK, 'deface_masks', f'sub-{subject}', f'sub-{subject}_space-fmriprepT1w_removed.nii.gz')
    ref = nib.load(ref_fn)
    if op.exists(out):
        m = np.asanyarray(nib.load(out).dataobj) > 0
        assert m.shape == ref.shape[:3]
        return m, 'existing'
    local = op.join(tmpdir, 'preproc_T1w.nii.gz')
    shutil.copyfile(ref_fn, local)
    refdata = np.asanyarray(ref.dataobj).astype(np.float32)
    head = head_mask(refdata)
    cands = []
    for weight in FLIRT_WEIGHTS:
        mat = op.join(tmpdir, f'template_to_preproc_{weight}.mat')
        reg = op.join(tmpdir, f'template_reg_{weight}.nii.gz')
        run(['flirt', '-in', TEMPLATE, '-ref', local, *weight_args(weight, local, tmpdir),
             '-omat', mat, '-cost', 'mutualinfo', '-out', reg])
        warped = op.join(tmpdir, f'facemask_warped_{weight}.nii.gz')
        run(['flirt', '-in', FACEMASK, '-ref', local, '-applyxfm', '-init', mat, '-out', warped])
        m = np.asanyarray(nib.load(warped).dataobj) < MASK_THRESHOLD
        t = np.asanyarray(nib.load(reg).dataobj).astype(np.float32)
        c = dict(weight=weight, mat=mat, removed=m,
                 r_template=float(np.corrcoef(t[head], refdata[head])[0, 1]),
                 brain_voxels=int((m & brain).sum()),
                 frac_head=float((m & head).sum() / head.sum()))
        c['valid'] = c['brain_voxels'] == 0 and FRAC_HEAD_RANGE[0] <= c['frac_head'] <= FRAC_HEAD_RANGE[1]
        print(f'  template weight={weight}: r={c["r_template"]:.3f} brain voxels={c["brain_voxels"]} '
              f'head removed={c["frac_head"]:.3f} valid={c["valid"]}', flush=True)
        cands.append(c)
    # pydeface's own registration (no weight) unless it fails the checks; the template-to-image
    # correlation does not separate good from failed registrations, so it is recorded, not used
    valid = [c for c in cands if c['valid']]
    assert valid, f'sub-{subject}: no valid template registration {[(c["weight"], c["brain_voxels"], c["frac_head"]) for c in cands]}'
    best = valid[0]
    m = extend_upward(best['removed'], ref, brain)
    makedirs_for(out)
    nib.Nifti1Image(m.astype(np.uint8), ref.affine).to_filename(out)
    shutil.copyfile(best['mat'], out.replace('_removed.nii.gz', '_template.mat'))
    with open(out.replace('_removed.nii.gz', '_template.json'), 'w') as f:
        json.dump([{k: v for k, v in c.items() if k not in ('removed', 'mat')} | {'chosen': c is best}
                   for c in cands], f, indent=2)
    return m, f'new (template weight={best["weight"]})'


# ---------------------------------------------------------------- QC renders

def depth_render(data, axis, from_end, thr):
    above = data > thr
    if from_end:
        above = np.flip(above, axis=axis)
    hit = above.any(axis=axis)
    depth = np.argmax(above, axis=axis).astype(float)
    shade = 1.0 - depth / above.shape[axis]
    gy, gx = np.gradient(np.nan_to_num(np.where(hit, depth, above.shape[axis])))
    light = np.clip(0.6 + 0.08 * (gx + gy), 0, 1)
    return np.where(hit, 0.35 * shade + 0.65 * light, np.nan)


def render(defaced_fn, removed, brain, out_png, title):
    img = nib.load(defaced_fn)
    canon = nib.as_closest_canonical(img)
    # bring the masks along with the same reorientation
    ornt = nib.orientations.ornt_transform(nib.io_orientation(img.affine), nib.io_orientation(canon.affine))
    removed = nib.orientations.apply_orientation(removed, ornt).astype(bool)
    brain = nib.orientations.apply_orientation(brain, ornt).astype(bool)
    data = np.asanyarray(canon.dataobj).astype(float)
    sm = ndimage.gaussian_filter(data, 1.0)
    # MP2RAGE UNI has a noisy background: threshold well above it
    thr = 0.15 * np.percentile(sm, 99)
    sm_head = np.where(ndimage.binary_opening(sm > thr, iterations=2), sm, 0)
    front = depth_render(sm_head, axis=1, from_end=True, thr=thr)
    side = depth_render(sm_head, axis=0, from_end=False, thr=thr)
    x_mid = data.shape[0] // 2
    zs = np.where((removed & (sm > thr)).any(axis=(0, 1)))[0]
    z_orb = int(np.clip(np.percentile(zs, 75) if len(zs) else data.shape[2] // 3, 0, data.shape[2] - 1))
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))
    axes[0].imshow(front.T, origin='lower', cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Frontal depth render')
    axes[1].imshow(side.T, origin='lower', cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Lateral depth render (from left)')
    vmax = np.percentile(data, 99.5)
    for ax, sl, rm, br, t in [(axes[2], data[x_mid], removed[x_mid], brain[x_mid],
                               'Mid-sagittal: removed (red), brain (cyan)'),
                              (axes[3], data[:, :, z_orb], removed[:, :, z_orb], brain[:, :, z_orb],
                               f'Axial z={z_orb}')]:
        ax.imshow(sl.T, origin='lower', cmap='gray', vmax=vmax)
        ax.imshow(np.ma.masked_where(~rm.T, rm.T), origin='lower', cmap='autumn', alpha=0.35)
        if br.any():
            ax.contour(br.T, levels=[0.5], colors='c', linewidths=0.6)
        ax.set_title(t)
    for ax in axes:
        ax.axis('off')
    fig.suptitle(title, fontsize=9)
    makedirs_for(out_png)
    fig.savefig(out_png, dpi=70, bbox_inches='tight')
    plt.close(fig)
    np.savez_compressed(out_png.replace('.png', '_renders.npz'), front=front, side=side)


# ---------------------------------------------------------------- grid -> fMRIPrep space

def map_grid(subject, prim, ref, ref_fn, t2_fn, mapped, images, tmpdir, gname):
    """raw-voxel -> fMRIPrep-T1w-voxel mapping of one grid, scored against a same-contrast target.

    - T1w (UNI) -> fMRIPrep T1w; T2w -> fMRIPrep T2w (on the T1w grid).
    - inversion-only grid with a bridge UNI image on the same grid (sub-04 ses-1) -> the bridge
      is mapped to the fMRIPrep T1w.
    - other inversion-only grid -> rigid FLIRT to the same inversion of an already mapped grid
      (another session), composed with that grid's mapping.
    For the first two, the header mapping and FLIRT are both scored; headers are used if
    r >= R_MIN and not clearly worse than FLIRT."""
    moving_fn, moving_img = prim['src'], prim['img']
    bridge = BRIDGE_UNI.get((subject, prim['ses']))
    if prim['suffix'].startswith('inv') and bridge:
        moving_fn = op.join(tmpdir, 'bridge_T1w.nii.gz')
        shutil.copyfile(op.join(SOURCE, bridge), moving_fn)
        moving_img = nib.load(moving_fn)
        assert moving_img.shape == prim['img'].shape and np.allclose(moving_img.affine, prim['img'].affine, atol=1e-4)
        target, target_desc = ref_fn, f'the fMRIPrep T1w via the original UNI image ({op.basename(bridge)})'
    elif prim['suffix'].startswith('inv'):
        same = [im for im in images if im['suffix'] == prim['suffix'] and im['rel'] in mapped]
        assert same, f'{gname}: no mapped {prim["suffix"]} to register to'
        other = same[0]
        v2v_reg, mat, r, _ = flirt_vox2vox(prim['src'], other['src'], tmpdir, gname)
        shutil.copyfile(mat, op.join(WORK, 'deface_masks', f'sub-{subject}', f'{gname}_flirt.mat'))
        return dict(primary=prim['rel'], reference=other['rel'], r_header=float('nan'), r_flirt=r, r_used=r,
                    method=f'rigid FLIRT registration to {op.basename(other["rel"])}, then its mapping',
                    vox2vox=(mapped[other['rel']] @ v2v_reg).tolist())
    elif prim['suffix'] == 'T2w' and t2_fn is not None:
        target, target_desc = t2_fn, 'the fMRIPrep T2w'
    else:
        target, target_desc = ref_fn, 'the fMRIPrep T1w'
    target_img = nib.load(target)
    if prim['suffix'] == 'T2w' and t2_fn is not None:
        # FreeSurfer registered this very image for its pial refinement (bbregister): use that
        fs = freesurfer_vox2vox(subject, moving_img, ref)
        if fs is not None:
            r_fs = corr_in_head(target_img, fs[0], moving_img)
            print(f'  {gname}: FreeSurfer bbregister ({op.relpath(fs[1], SOURCE)}): r={r_fs:.3f}', flush=True)
            if r_fs >= R_MIN:
                return dict(primary=prim['rel'], reference=op.relpath(target, SOURCE), r_header=float('nan'),
                            r_flirt=float('nan'), r_used=r_fs,
                            method=f'FreeSurfer bbregister ({op.relpath(fs[1], SOURCE)}), scored against {target_desc}',
                            vox2vox=fs[0].tolist())
    v2v_h = np.linalg.inv(ref.affine) @ moving_img.affine
    r_h = corr_in_head(target_img, v2v_h, moving_img)
    v2v_f, mat, r_f, _ = flirt_vox2vox(moving_fn, target, tmpdir, gname)
    shutil.copyfile(mat, op.join(WORK, 'deface_masks', f'sub-{subject}', f'{gname}_flirt.mat'))
    use_header = r_h >= R_MIN and r_h >= r_f - 0.02
    return dict(primary=prim['rel'], reference=op.relpath(target, SOURCE), r_header=r_h, r_flirt=r_f,
                r_used=r_h if use_header else r_f,
                method=('image headers' if use_header else 'rigid FLIRT registration') + f' ({target_desc})',
                vox2vox=(v2v_h if use_header else v2v_f).tolist())


# ---------------------------------------------------------------- main

def main(subject):
    subject = f'{int(subject):02d}'
    assert subject in get_subjects()
    ref_fn = fmriprep_anat(subject, 'preproc_T1w')
    assert ref_fn, f'no fMRIPrep T1w for sub-{subject}'
    ref = nib.load(ref_fn)
    brain_ref = np.asanyarray(nib.load(ref_fn.replace('_desc-preproc_T1w', '_desc-brain_mask')).dataobj) > 0
    brain_dil_ref = ndimage.binary_dilation(brain_ref, iterations=3)
    # fMRIPrep's T2w on the T1w grid (sub-04 has two on disk; the first on the T1w grid,
    # in sorted order, is the registration target for the raw T2w images)
    t2_fn = None
    for f in fmriprep_anat(subject, 'preproc_T2w', single=False):
        t2 = nib.load(f)
        if t2.shape == ref.shape and np.allclose(t2.affine, ref.affine, atol=1e-4):
            t2_fn = t2_fn or f
            print(f'fMRIPrep T2w on the T1w grid: {f}' + ('' if t2_fn == f else ' (not used)'))
        else:
            print(f'fMRIPrep T2w not on the T1w grid, not used: {f}')

    mask_dir = op.join(WORK, 'deface_masks', f'sub-{subject}')
    rows = []
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmpdir:
        removed_ref, how = ref_removal_mask(subject, ref_fn, brain_ref, tmpdir)
        print(f'face mask in fMRIPrep space ({how}): {removed_ref.sum()} voxels', flush=True)

        images = []
        for ses, suffix, _ in anat_sources(subject):
            rel = anat_release_name(subject, ses, suffix)
            src = op.join(WORK, 'undefaced', 'raw', rel)
            assert op.exists(src), f'not staged: {src} (run stage_anat first)'
            images.append(dict(ses=ses, suffix=suffix, rel=rel, src=src, img=nib.load(src)))

        # group by grid
        groups = []
        for im in images:
            for g in groups:
                g0 = g[0]
                if (g0['ses'] == im['ses'] and g0['img'].shape == im['img'].shape
                        and np.allclose(g0['img'].affine, im['img'].affine, atol=1e-4)):
                    g.append(im)
                    break
            else:
                groups.append([im])

        for g in groups:
            g.sort(key=lambda im: ANAT_SUFFIXES.index(im['suffix']))
        # groups with a UNI/T2w image first: an inversion-only grid may be registered to a
        # same-suffix image of an already mapped grid
        groups.sort(key=lambda g: g[0]['suffix'].startswith('inv'))
        mapped = {}   # rel -> vox2vox (raw voxel -> fMRIPrep T1w voxel)
        for g in groups:
            prim = g[0]
            gname = f'sub-{subject}_{prim["ses"]}_grid-{prim["suffix"]}'
            map_fn = op.join(mask_dir, f'{gname}_vox2vox.json')
            if op.exists(map_fn):
                with open(map_fn) as f:
                    mapping = json.load(f)
            else:
                mapping = map_grid(subject, prim, ref, ref_fn, t2_fn, mapped, images, tmpdir, gname)
                makedirs_for(map_fn)
                with open(map_fn, 'w') as f:
                    json.dump(mapping, f, indent=2)
            v2v = np.array(mapping['vox2vox'])
            for im in g:
                mapped[im['rel']] = v2v
            print(f'{gname}: {mapping["method"]} (r_header={mapping["r_header"]:.3f}, '
                  f'r_flirt={mapping["r_flirt"]:.3f}, r_used={mapping["r_used"]:.3f}) '
                  f'for {[im["suffix"] for im in g]}', flush=True)

            for im in g:
                img, shape = im['img'], im['img'].shape[:3]
                name = op.basename(im['rel'])
                mask_dst = op.join(mask_dir, name.replace('.nii.gz', '_removed.nii.gz'))
                if op.exists(mask_dst):
                    removed = np.asanyarray(nib.load(mask_dst).dataobj) > 0
                    assert removed.shape == shape
                else:
                    removed = resample(removed_ref, v2v, shape, order=1, cval=1.0) > 0.01
                    nib.Nifti1Image(removed.astype(np.uint8), img.affine).to_filename(mask_dst)
                brain = resample(brain_ref, v2v, shape, order=0) > 0.5
                brain_dil = resample(brain_dil_ref, v2v, shape, order=0) > 0.5
                dst = op.join(WORK, 'defaced', im['rel'])
                copy_nifti_clean_header(im['src'], dst, data_transform=lambda a: np.where(removed, 0, a))
                verify_same_image(im['src'], dst, allow_changed_voxels=removed)
                head = head_mask(np.asanyarray(img.dataobj).astype(np.float32))
                row = dict(subject=subject, session=im['ses'], suffix=im['suffix'], file=im['rel'],
                           grid_primary=prim['suffix'], mapping=mapping['method'],
                           r_header=mapping['r_header'], r_flirt=mapping['r_flirt'], r_used=mapping['r_used'],
                           verify_ok=True, n_removed=int(removed.sum()),
                           frac_head_voxels_removed=float((removed & head).sum() / head.sum()),
                           brain_voxels_removed=int((removed & brain).sum()),
                           dilated_brain_voxels_removed=int((removed & brain_dil).sum()),
                           mask_version=MASK_VERSION, shift_up_mm=SHIFT_UP_MM,
                           defacing_method=method_description(mapping['method']))
                render(dst, removed, brain,
                       op.join(WORK, 'qc', f'sub-{subject}', name.replace('.nii.gz', '.png')),
                       f'{name}  ({mapping["method"]}; r={mapping["r_used"]:.2f})')
                print({k: row[k] for k in ('file', 'frac_head_voxels_removed', 'brain_voxels_removed',
                                           'dilated_brain_voxels_removed')}, flush=True)
                rows.append(row)

    out = op.join(WORK, 'qc', f'sub-{subject}_deface.tsv')
    makedirs_for(out)
    pd.DataFrame(rows).to_csv(out, sep='\t', index=False)
    print('done')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('subject')
    main(parser.parse_args().subject)
