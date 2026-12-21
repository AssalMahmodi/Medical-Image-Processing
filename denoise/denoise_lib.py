import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import convolve2d
from skimage.restoration import denoise_bilateral, denoise_nl_means, denoise_tv_chambolle
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
try:
    import bm3d  # Makinen et al., "Collaborative Filtering of Correlated Noise", 2020
except ImportError:
    bm3d = None


def add_rician(img, sigma, rng):
    n1, n2 = rng.normal(0, sigma, img.shape), rng.normal(0, sigma, img.shape)
    return np.sqrt((img + n1) ** 2 + n2 ** 2).astype(np.float32)


def estimate_noise(img):
    """Immerkaer (1996) fast noise-sigma estimate (no reference needed)."""
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])
    h, w = img.shape
    s = np.abs(convolve2d(img, M, mode="valid")).sum()
    return float(s * np.sqrt(0.5 * np.pi) / (6.0 * (h - 2) * (w - 2)))


METHODS = {
    "Median":    lambda x, s: ndi.median_filter(x, size=3),
    "Gaussian":  lambda x, s: ndi.gaussian_filter(x, 1.0),
    "Bilateral": lambda x, s: denoise_bilateral(x, sigma_color=0.1, sigma_spatial=2, channel_axis=None),
    "NLM":       lambda x, s: denoise_nl_means(x, patch_size=5, patch_distance=6, h=0.8 * s, sigma=s, fast_mode=True),
    "TV":        lambda x, s: denoise_tv_chambolle(x, weight=max(s * 2, 0.05)),
}
if bm3d is not None:
    METHODS["BM3D"] = lambda x, s: np.clip(bm3d.bm3d(x, sigma_psd=s), 0, 1)


def metrics(ref, img):
    return psnr(ref, img, data_range=1.0), ssim(ref, img, data_range=1.0)
