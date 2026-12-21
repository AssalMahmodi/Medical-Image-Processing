import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, segmentation, morphology
from sklearn.cluster import KMeans
import SimpleITK as sitk


def clean_mask(m, min_size=30):
    m = morphology.remove_small_objects(m.astype(bool), min_size)
    return ndi.binary_fill_holes(m)


def multiotsu(img):
    brain = img > 0.05
    if brain.sum() < 100:
        return np.zeros_like(img, bool)
    t = filters.threshold_multiotsu(img[brain], classes=3)
    return clean_mask(img > t[-1])


def kmeans(img):
    brain = img > 0.05
    if brain.sum() < 100:
        return np.zeros_like(img, bool)
    km = KMeans(3, n_init=5, random_state=0).fit(img[brain].reshape(-1, 1))
    top = np.argmax(km.cluster_centers_.ravel())
    m = np.zeros_like(img, bool); m[brain] = km.labels_ == top
    return clean_mask(m)


def region_growing(img):
    sm = ndi.gaussian_filter(img, 2)
    if (img > 0.05).sum() < 100:
        return np.zeros_like(img, bool)
    seed = np.unravel_index(np.argmax(sm), sm.shape)
    lo = filters.threshold_multiotsu(img[img > 0.05], classes=3)[-1]
    sitk_img = sitk.GetImageFromArray(img.astype(np.float32))
    r = sitk.ConnectedThreshold(sitk_img, seedList=[(int(seed[1]), int(seed[0]))], lower=float(lo), upper=1.0)
    return clean_mask(sitk.GetArrayFromImage(r).astype(bool))


def watershed(img):
    brain = img > 0.05
    if brain.sum() < 100:
        return np.zeros_like(img, bool)
    t = filters.threshold_multiotsu(img[brain], classes=3)
    markers = np.zeros_like(img, np.int32)
    markers[img < t[0]] = 1
    markers[img > t[-1] + 0.1] = 2
    lab = segmentation.watershed(filters.sobel(ndi.gaussian_filter(img, 1)), markers)
    return clean_mask(lab == 2)


def chan_vese(img):
    ls = segmentation.morphological_chan_vese(img, num_iter=60, init_level_set="checkerboard", smoothing=2)
    ls = ls.astype(bool)
    if img[ls].mean() < img[~ls].mean():
        ls = ~ls
    return clean_mask(ls & (img > 0.05))


METHODS = {"MultiOtsu": multiotsu, "KMeans": kmeans, "RegionGrowing": region_growing,
           "Watershed": watershed, "ChanVese": chan_vese}


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u
