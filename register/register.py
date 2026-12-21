"""Optional task: 2D registration with three SimpleITK methods (translation, affine, B-spline).
Fixed = slices 50-52 of volume A, moving = slices 60-62 of volume B (e.g. T1 and T2 of one BraTS patient).
Metrics: Mutual Information (SimpleITK metric value, lower = better) and NCC before/after.
Usage: python register/register.py --fixed a_t1.nii.gz --moving b_t2.nii.gz"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, SimpleITK as sitk
from common import load_volume, normalize, save_png

def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-8))

def run(fixed, moving, kind):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(32); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.3, 1)
    R.SetInterpolator(sitk.sitkLinear); R.SetOptimizerAsGradientDescent(1.0, 150); R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0])
    if kind == "Translation": tx = sitk.TranslationTransform(2)
    elif kind == "Affine": tx = sitk.AffineTransform(2)
    else: tx = sitk.BSplineTransformInitializer(fixed, [6, 6])
    R.SetInitialTransform(tx, inPlace=False)
    out = R.Execute(fixed, moving)
    return sitk.Resample(moving, fixed, out, sitk.sitkLinear, 0.0), R.GetMetricValue()

p = argparse.ArgumentParser(); p.add_argument("--fixed", required=True); p.add_argument("--moving", required=True)
p.add_argument("--out", default="results/register"); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
A, B = load_volume(a.fixed), load_volume(a.moving)
lines = ["pair\tmethod\tNCC_before\tNCC_after\tMI_metric"]
for n, (ia, ib) in enumerate(zip([50, 51, 52], [60, 61, 62]), 1):
    fa, mb = normalize(np.rot90(A[:, :, ia])), normalize(np.rot90(B[:, :, ib]))
    F, M = sitk.GetImageFromArray(fa), sitk.GetImageFromArray(mb)
    for kind in ["Translation", "Affine", "BSpline"]:
        res, mi = run(F, M, kind); r = sitk.GetArrayFromImage(res)
        save_png(r, f"{a.out}/RegisterImg_{n}_{kind}.png")
        lines.append(f"{n}\t{kind}\t{ncc(fa, mb):.4f}\t{ncc(fa, r):.4f}\t{mi:.4f}")
open(f"{a.out}/metrics.txt", "w").write("\n".join(lines)); print("\n".join(lines))
