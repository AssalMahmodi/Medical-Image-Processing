"""Compare segmentation methods on 40 middle slices using BraTS FLAIR + ground-truth mask.
Usage: python segment/segment_train.py --img x_flair.nii.gz --mask x_seg.nii.gz [--unet results/unet.pt]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_volume, middle_slices, normalize, save_png
from segment_lib import METHODS, dice, iou

p = argparse.ArgumentParser()
p.add_argument("--img", required=True); p.add_argument("--mask", required=True)
p.add_argument("--out", default="results/segment"); p.add_argument("--unet", default=None)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)

methods = dict(METHODS)
if a.unet:
    import torch; from unet import UNet, predict
    net = UNet(); net.load_state_dict(torch.load(a.unet, map_location="cpu"))
    methods["UNet"] = lambda x: predict(net, x)

_, imgs = middle_slices(load_volume(a.img), 40)
_, gts = middle_slices(load_volume(a.mask) > 0, 40)
names = list(methods); rows = []; demo = None
for i, (s, g) in enumerate(zip(imgs, gts), 1):
    x = normalize(s); preds = {n: methods[n](x) for n in names}
    for n, m in preds.items():
        save_png(m.astype(float), f"{a.out}/SegmentImgTrain_{i}_{n}.png")
    rows.append([(dice(preds[n], g), iou(preds[n], g)) for n in names])
    if i == 20: demo = (x, g, preds)
R = np.array(rows)
with open(f"{a.out}/per_image_metrics.txt", "w") as f:
    f.write("image\t" + "\t".join(f"{n}_Dice\t{n}_IoU" for n in names) + "\n")
    for i, r in enumerate(R, 1):
        f.write(f"{i}\t" + "\t".join(f"{d:.4f}\t{j:.4f}" for d, j in r) + "\n")
with open(f"{a.out}/summary.txt", "w") as f:
    for n, (d, j) in sorted(zip(names, R.mean(0)), key=lambda t: -t[1][0]):
        f.write(f"{n:14s} mean Dice={d:.4f}  mean IoU={j:.4f}\n")
print(open(f"{a.out}/summary.txt").read())
x, g, preds = demo
fig, ax = plt.subplots(2, 4, figsize=(14, 7))
for a_, (t, im) in zip(ax.ravel(), [("Image", x), ("Ground truth", g)] + list(preds.items())):
    a_.imshow(im, cmap="gray"); a_.set_title(t); a_.axis("off")
plt.tight_layout(); plt.savefig(f"{a.out}/visual_comparison.png", dpi=120)
