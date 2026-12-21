"""Shared helpers: NIfTI loading, middle-slice selection, normalisation, PNG saving."""
import numpy as np
import nibabel as nib
from skimage import io, img_as_ubyte


def load_volume(path):
    return np.asarray(nib.load(path).get_fdata(), dtype=np.float32)


def middle_slices(vol, n=40, axis=2):
    """Return indices and the n slices centred on the middle of `axis`."""
    c = vol.shape[axis] // 2
    start = max(0, c - n // 2)
    idx = list(range(start, min(start + n, vol.shape[axis])))
    return idx, [np.rot90(np.take(vol, i, axis=axis)) for i in idx]


def normalize(img):
    lo, hi = np.percentile(img, (0.5, 99.5))
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def save_png(img, path):
    io.imsave(path, img_as_ubyte(np.clip(img, 0, 1)), check_contrast=False)
