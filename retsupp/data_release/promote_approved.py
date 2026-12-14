"""Copy visually approved defaced anatomicals from WORK/defaced into TARGET (the QC gate).

Reads WORK/qc/qc_approved.tsv (columns: file, approved, approver, date, note; written by a
person after looking at every image in the QC report). Only rows with approved == 'yes'
are copied; each image is verified again against its undefaced source and its stored
removal mask (kept voxels identical, removed voxels zero, same header geometry), and
must have removed no brain voxels. Anything not approved is refused and listed.

Usage: python -m retsupp.data_release.promote_approved
"""
import glob
import json
import os.path as op
import shutil
import sys

import nibabel as nib
import numpy as np
import pandas as pd

from retsupp.data_release.release import (TARGET, WORK, anat_release_name, anat_sources, get_subjects,
                                          makedirs_for, verify_same_image)


def main():
    appr = pd.read_csv(op.join(WORK, 'qc', 'qc_approved.tsv'), sep='\t', dtype=str).fillna('')
    ok = appr[appr['approved'].str.lower() == 'yes']
    assert (ok['approver'] != '').all() and (ok['date'] != '').all(), 'approver and date required'
    expected = {anat_release_name(s, ses, suf) for s in get_subjects() for ses, suf, _ in anat_sources(s)}
    qc = pd.concat([pd.read_csv(f, sep='\t', dtype={'subject': str})
                    for f in glob.glob(op.join(WORK, 'qc', 'sub-*_deface.tsv'))]).set_index('file')
    refused = sorted(expected - set(ok['file']))
    for rel in ok['file']:
        assert rel in expected, rel
        sub = rel.split('/')[0]
        removed = np.asanyarray(nib.load(op.join(WORK, 'deface_masks', sub, op.basename(rel).replace(
            '.nii.gz', '_removed.nii.gz'))).dataobj) > 0
        src = op.join(WORK, 'defaced', rel)
        verify_same_image(op.join(WORK, 'undefaced', 'raw', rel), src, allow_changed_voxels=removed)
        row = qc.loc[rel]
        assert row['brain_voxels_removed'] == 0, rel
        dst = op.join(TARGET, rel)
        makedirs_for(dst)
        shutil.copyfile(src, dst)
        with open(dst.replace('.nii.gz', '.json'), 'w') as f:
            json.dump({'Defaced': True, 'DefacingMethod': row['defacing_method']}, f, indent=2)
            f.write('\n')
        print('promoted', rel)
    print(f'{len(ok)} promoted; not approved (not in TARGET): {refused or "none"}')
    sys.exit(1 if refused else 0)


if __name__ == '__main__':
    main()
