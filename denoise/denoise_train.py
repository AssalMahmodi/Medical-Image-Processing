"""Compare denoising methods on 40 middle slices (synthetic Rician noise added to a clean volume).
Usage: python denoise/denoise_train.py --clean path/to/volume.nii.gz --out results/denoise
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_volume, middle_slices, normalize, save_png
from denoise_lib import METHODS, add_rician, estimate_noise, metrics

p = argparse.ArgumentParser()
p.add_argument("--clean", required=True)
p.add_argument("--out", default="results/denoise")
p.add_argument("--sigma", type=float, default=0.08)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

idx, slices = middle_slices(load_volume(a.clean), 40)
names = ["Noisy"] + list(METHODS)
rows, demo = [], None
for i, s in enumerate(slices, 1):
    clean = normalize(s)
    noisy = add_rician(clean, a.sigma, rng)
    sig = estimate_noise(noisy)
    outs = {"Noisy": noisy}
    for m, f in METHODS.items():
        outs[m] = f(noisy, sig)
        save_png(outs[m], f"{a.out}/NoisyImgTrain_{i}_{m}.png")
    save_png(noisy, f"{a.out}/NoisyImgTrain_{i}_Noisy.png")
    rows.append([metrics(clean, outs[n]) for n in names])
    if i == 20:
        demo = (clean, outs)

R = np.array(rows)  # [slice, method, (psnr, ssim)]
with open(f"{a.out}/per_image_metrics.txt", "w") as f:
    f.write("image\t" + "\t".join(f"{n}_PSNR\t{n}_SSIM" for n in names) + "\n")
    for i, r in enumerate(R, 1):
        f.write(f"{i}\t" + "\t".join(f"{v[0]:.3f}\t{v[1]:.4f}" for v in r) + "\n")
mean = R.mean(0)
with open(f"{a.out}/summary.txt", "w") as f:
    for n, (ps, ss) in sorted(zip(names, mean), key=lambda t: -t[1][0]):
        f.write(f"{n:10s} mean PSNR={ps:.3f} dB  mean SSIM={ss:.4f}\n")
print(open(f"{a.out}/summary.txt").read())

clean, outs = demo
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for a_, (t, im) in zip(ax.ravel(), [("Clean", clean)] + list(outs.items())):
    a_.imshow(im, cmap="gray", vmin=0, vmax=1); a_.set_title(t); a_.axis("off")
plt.tight_layout(); plt.savefig(f"{a.out}/visual_comparison.png", dpi=120)
