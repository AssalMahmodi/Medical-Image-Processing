"""Reads TestSegment.nii, segments every slice, saves mask volume + per-slice metrics.
Usage: python Segment_Test.py [--dir C:\\Hamrah\\Segment] [--method KMeans|...|UNet] [--mask TestSegment_mask.nii]
With a ground-truth mask: Dice/IoU. Without: area fraction of the segmented region."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, nibabel as nib
from common import normalize
from segment_lib import METHODS, dice, iou

p = argparse.ArgumentParser()
p.add_argument("--dir", default=r"C:\Hamrah\Segment"); p.add_argument("--method", default="KMeans")
p.add_argument("--mask", default=None); p.add_argument("--unet", default=None)
a = p.parse_args()
fn = METHODS.get(a.method)
if a.method == "UNet":
    import torch; from unet import UNet, predict
    net = UNet(); net.load_state_dict(torch.load(a.unet, map_location="cpu")); fn = lambda x: predict(net, x)

img = nib.load(os.path.join(a.dir, "TestSegment.nii")); vol = np.asarray(img.get_fdata(), np.float32)
gt = (np.asarray(nib.load(a.mask).get_fdata()) > 0) if a.mask else None
out = np.zeros(vol.shape, np.uint8)
with open(os.path.join(a.dir, "Segment_metrics.txt"), "w") as f:
    f.write("slice\tarea_fraction" + ("\tDice\tIoU" if gt is not None else "") + "\n")
    for k in range(vol.shape[2]):
        m = fn(normalize(vol[:, :, k])); out[:, :, k] = m
        line = f"{k+1}\t{m.mean():.5f}"
        if gt is not None: line += f"\t{dice(m, gt[:, :, k]):.4f}\t{iou(m, gt[:, :, k]):.4f}"
        f.write(line + "\n")
nib.save(nib.Nifti1Image(out, img.affine), os.path.join(a.dir, f"TestSegment_{a.method}_mask.nii"))
print("done")
