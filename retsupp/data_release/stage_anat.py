"""Stage the raw anatomicals of one subject into WORK/undefaced (NOT into TARGET).

Every raw anatomical (MP2RAGE UNI as *_T1w, both MP2RAGE inversions, T2w; all
sessions) is copied with the NIfTI free-text header fields blanked, gzipped
without file name / mtime, voxel data byte-identical, and verified against the
source. deface_subject.py and promote_approved.py take it from there.

Usage: python -m retsupp.data_release.stage_anat 03
"""
import argparse
import os.path as op

import nibabel as nib
import numpy as np

from retsupp.data_release.release import (WORK, anat_release_name, anat_sources,
                                          copy_nifti_clean_header, get_subjects, verify_same_image)


def main(subject):
    subject = f'{int(subject):02d}'
    assert subject in get_subjects(), f'sub-{subject} is not part of the release'
    for ses, suffix, src in anat_sources(subject):
        img = nib.load(src)
        assert img.ndim == 3, (src, img.shape)
        slope, inter = img.header.get_slope_inter()
        # Zeroing a stored voxel must give 0 after scaling.
        assert inter is None or inter == 0 or np.isnan(inter), f'{src}: scl_inter={inter}'
        dst = op.join(WORK, 'undefaced', 'raw', anat_release_name(subject, ses, suffix))
        copy_nifti_clean_header(src, dst)
        verify_same_image(src, dst)
        print(f'  {op.relpath(dst, WORK)}  {img.shape} {img.get_data_dtype()}', flush=True)
    print('done')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('subject')
    main(parser.parse_args().subject)
