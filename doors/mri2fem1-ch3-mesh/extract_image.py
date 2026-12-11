"""MRI2FEM I door: the T1-weighted image the chapter 3 pipeline starts from,
as one small file for the frames (nibabel reads FreeSurfer's .mgz; the frames'
environment has no nibabel).

From the book's open data set (Zenodo 4899120, CC BY 4.0;
freesurfer/ernie/mri/): orig.mgz (the T1 series, conformed to 256^3 voxels of
1 mm by recon-all) and brainmask.mgz (recon-all's skull-stripped brain). Only
the brain and a few millimetres around it are kept (the mask dilated by
MARGIN voxels): no face or other identifying features in the frames.
Written: the cropped image and mask (uint8), the voxel-to-surface-RAS affine
of the crop (the coordinates of lh.pial and the meshes, mm) and the
intensity window (1st-99.5th percentile inside the mask).

Usage: python extract_image.py <freesurfer subject dir> <out.npz>
"""

import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

MARGIN = 4  # voxels (mm) around the brain


def main(subject, out):
    mri = Path(subject) / "mri"
    img = nib.load(mri / "orig.mgz")
    vol = np.asarray(img.dataobj)
    brain = np.asarray(nib.load(mri / "brainmask.mgz").dataobj) > 0
    mask = ndimage.binary_dilation(brain, iterations=MARGIN)
    idx = np.argwhere(mask)
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    aff = img.header.get_vox2ras_tkr().copy()
    aff[:3, 3] += aff[:3, :3] @ lo  # voxel (0, 0, 0) of the crop
    inside = vol[mask]
    window = np.percentile(inside, [1, 99.5])
    np.savez_compressed(
        out,
        vol=vol[crop].astype(np.uint8),
        mask=mask[crop].astype(np.uint8),
        affine=aff,
        window=window,
    )
    print(f"crop {vol[crop].shape} of {vol.shape}; window {window}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
