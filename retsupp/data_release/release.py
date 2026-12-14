"""Shared constants and helpers for the OpenNeuro release of ds-retsupp.

Layout (all on the cluster share):
- SOURCE : the canonical working dataset. Only ever read, never written.
- TARGET : the upload tree. Only de-identified data may land here; defaced
           anatomicals enter it only through promote_approved.py (qc_approved.tsv).
- WORK   : scratch for the release. Holds the *undefaced* anatomicals
           (header-cleaned), the defacing masks, the defaced images awaiting
           visual approval and the QC output. Never uploaded; delete after
           publication.

Ported from retinonumeral/data_release (same byte-level copy + verify).
"""
import glob
import gzip
import os
import os.path as op
import shutil

import nibabel as nib
import numpy as np
import yaml

SOURCE = os.environ.get('RS_RELEASE_SOURCE', '/shares/zne.uzh/gdehol/ds-retsupp')
TARGET = os.environ.get('RS_RELEASE_TARGET', '/shares/zne.uzh/gdehol/ds-retsupp-openneuro')
WORK = os.environ.get('RS_RELEASE_WORK', '/shares/zne.uzh/gdehol/ds-retsupp-openneuro-work')

# Ethics approval covering the study (dataset_description.json EthicsApprovals).
ETHICS_APPROVAL = 'VCWE-2021-173'

# Free-text NIfTI-1 header fields; cleared in every released raw image.
NIFTI_TEXT_FIELDS = ['descrip', 'aux_file', 'db_name', 'intent_name']

REPO_SUBJECTS_YML = op.join(op.dirname(op.dirname(__file__)), 'data', 'subjects.yml')

# Raw anatomical suffixes (all carry the face). Order = preference for the image of a
# grid group that is registered; its siblings on the identical grid reuse its mapping.
ANAT_SUFFIXES = ['T1w', 'inv-2_MP2RAGE', 'inv-1_MP2RAGE', 'T2w']


# Released sample = the paper's 28. sub-01 and sub-02 (scanned with a faulty block order,
# AA BBB CCC DDD A) and the pilot sub-01.small are not released.
NOT_RELEASED = ['01', '02']


def get_subjects():
    """Released subjects: subjects.yml (1-30) minus NOT_RELEASED."""
    with open(REPO_SUBJECTS_YML) as f:
        subjects = [f'{int(s):02d}' for s in yaml.safe_load(f)]
    assert subjects == [f'{i:02d}' for i in range(1, 31)], subjects
    released = [s for s in subjects if s not in NOT_RELEASED]
    assert len(released) == 28
    return released


def anat_sources(subject):
    """Raw anatomical images of a subject: list of (session, suffix, path).
    Anything else in anat/ (e.g. sub-04's *_T1w.nii.gz.bak.gz) is ignored."""
    out = []
    for ses_dir in sorted(glob.glob(op.join(SOURCE, f'sub-{subject}', 'ses-*'))):
        ses = op.basename(ses_dir)
        for suffix in ANAT_SUFFIXES:
            fn = op.join(ses_dir, 'anat', f'sub-{subject}_{ses}_{suffix}.nii.gz')
            if op.exists(fn):
                out.append((ses, suffix, fn))
    assert out, f'no anatomicals for sub-{subject} (stale mount?)'
    return out


def anat_release_name(subject, ses, suffix):
    return f'sub-{subject}/{ses}/anat/sub-{subject}_{ses}_{suffix}.nii.gz'


def makedirs_for(fn):
    os.makedirs(op.dirname(fn), exist_ok=True)


def _open(fn):
    return gzip.open(fn, 'rb') if fn.endswith('.gz') else open(fn, 'rb')


class _BytesReader:
    def __init__(self, b):
        self.b, self.pos = b, 0

    def read(self, n=-1):
        out = self.b[self.pos:] if n < 0 else self.b[self.pos:self.pos + n]
        self.pos += len(out)
        return out

    def seek(self, pos, whence=0):
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else len(self.b) + pos)

    def tell(self):
        return self.pos


def copy_nifti_clean_header(src, dst, data_transform=None):
    """Copy a NIfTI-1 image to `dst` (.nii.gz) with the free-text header fields
    blanked, byte-for-byte otherwise.

    The 348-byte header is re-serialised; extensions and the voxel data are
    copied unchanged, so datatype, scl_slope/inter, qform/sform and every voxel
    stay identical (no nibabel round-trip of the data, no rescaling).

    data_transform: optional callable(raw_array) -> raw_array applied to the
    *unscaled* voxel array (defacing: zero face voxels in the stored datatype).
    """
    assert dst.endswith('.nii.gz'), dst
    with _open(src) as f:
        raw = f.read()
    hdr = nib.Nifti1Header.from_fileobj(_BytesReader(raw), check=False)
    for field in NIFTI_TEXT_FIELDS:
        hdr[field] = b''
    vox_offset = int(hdr['vox_offset'])
    head = hdr.binaryblock + raw[348:vox_offset]

    if data_transform is None:
        body = raw[vox_offset:]
    else:
        dtype = hdr.get_data_dtype()
        shape = hdr.get_data_shape()
        n = int(np.prod(shape)) * dtype.itemsize
        arr = np.frombuffer(raw[vox_offset:vox_offset + n], dtype=dtype).reshape(shape, order='F')
        new = np.asarray(data_transform(arr.copy()), dtype=dtype)
        assert new.shape == arr.shape
        body = new.tobytes(order='F') + raw[vox_offset + n:]

    makedirs_for(dst)
    tmp = dst + '.part'
    # No file name and mtime=0 in the gzip header (bids-validator privacy checks).
    with open(tmp, 'wb') as raw_out, gzip.GzipFile(filename='', mode='wb', fileobj=raw_out,
                                                   compresslevel=6, mtime=0) as f:
        f.write(head)
        f.write(body)
    os.replace(tmp, dst)


def verify_same_image(src, dst, allow_changed_voxels=None):
    """Assert that dst has the same geometry, datatype, scaling and voxel values
    as src. allow_changed_voxels: boolean array of voxels that may differ
    (defacing); those must be 0 in dst."""
    a, b = nib.load(src), nib.load(dst)
    assert a.shape == b.shape, (a.shape, b.shape)
    assert a.get_data_dtype() == b.get_data_dtype(), (a.get_data_dtype(), b.get_data_dtype())
    assert np.array_equal(a.header.get_qform(), b.header.get_qform())
    assert np.array_equal(a.header.get_sform(), b.header.get_sform())
    assert a.header.get_slope_inter() == b.header.get_slope_inter() or \
        all(x is None or np.isnan(x) for x in a.header.get_slope_inter() + b.header.get_slope_inter())
    ua = np.asanyarray(a.dataobj.get_unscaled())
    ub = np.asanyarray(b.dataobj.get_unscaled())
    if allow_changed_voxels is None:
        assert np.array_equal(ua, ub, equal_nan=ua.dtype.kind == 'f'), f'voxel data differ: {src} vs {dst}'
    else:
        keep = ~allow_changed_voxels
        assert np.array_equal(ua[keep], ub[keep], equal_nan=ua.dtype.kind == 'f'), \
            f'kept voxels differ: {src} vs {dst}'
        assert not np.any(ub[allow_changed_voxels]), f'removed voxels not zero in {dst}'
    for field in NIFTI_TEXT_FIELDS:
        assert not b.header[field].tobytes().strip(b'\x00'), (dst, field)


def copy_file(src, dst):
    makedirs_for(dst)
    shutil.copyfile(src, dst)  # follows symlinks; no metadata / timestamps
