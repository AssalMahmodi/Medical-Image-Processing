"""Reads TestNoise.nii from the folder, denoises every slice, saves result + per-slice metrics.
Usage: python Denoise_Test.py [--dir C:\\Hamrah\\Noise] [--method NLM] [--clean TestClean.nii]
Without a clean reference the metric is Immerkaer's estimated noise sigma (before/after).
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, nibabel as nib
from common import normalize
from denoise_lib import METHODS, estimate_noise, metrics

p = argparse.ArgumentParser()
p.add_argument("--dir", default=r"C:\Hamrah\Noise")
p.add_argument("--method", default="NLM" if "BM3D" not in METHODS else "BM3D")
p.add_argument("--clean", default=None)
a = p.parse_args()

img = nib.load(os.path.join(a.dir, "TestNoise.nii"))
vol = np.asarray(img.get_fdata(), dtype=np.float32)
ref = np.asarray(nib.load(a.clean).get_fdata(), dtype=np.float32) if a.clean else None
out = np.zeros_like(vol)
with open(os.path.join(a.dir, "Denoise_metrics.txt"), "w") as f:
    f.write("slice\tsigma_before\tsigma_after" + ("\tPSNR\tSSIM" if ref is not None else "") + "\n")
    for k in range(vol.shape[2]):
        s = vol[:, :, k]
        lo, hi = np.percentile(s, (0.5, 99.5)); hi = hi if hi > lo else lo + 1
        x = np.clip((s - lo) / (hi - lo), 0, 1)
        sb = estimate_noise(x)
        y = METHODS[a.method](x, sb)
        out[:, :, k] = y * (hi - lo) + lo
        line = f"{k+1}\t{sb:.4f}\t{estimate_noise(y):.4f}"
        if ref is not None:
            ps, ss = metrics(normalize(ref[:, :, k]), y); line += f"\t{ps:.3f}\t{ss:.4f}"
        f.write(line + "\n")
nib.save(nib.Nifti1Image(out, img.affine, img.header), os.path.join(a.dir, f"TestNoise_{a.method}.nii"))
print("done")
