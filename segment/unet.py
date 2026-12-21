"""Small 2D U-Net (Ronneberger et al., 2015, arXiv:1505.04597) for whole-tumour segmentation.
Train: python segment/unet.py --root /path/BraTS2020 --out results/unet.pt
Expects folders with *_flair.nii* and *_seg.nii* (BraTS layout)."""
import argparse, glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch, torch.nn as nn
from common import load_volume, normalize


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(s, c=16):
        super().__init__()
        s.e1, s.e2, s.e3, s.b = block(1, c), block(c, 2 * c), block(2 * c, 4 * c), block(4 * c, 8 * c)
        s.u3, s.d3 = nn.ConvTranspose2d(8 * c, 4 * c, 2, 2), block(8 * c, 4 * c)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), block(4 * c, 2 * c)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), block(2 * c, c)
        s.out, s.pool = nn.Conv2d(c, 1, 1), nn.MaxPool2d(2)

    def forward(s, x):
        e1 = s.e1(x); e2 = s.e2(s.pool(e1)); e3 = s.e3(s.pool(e2)); b = s.b(s.pool(e3))
        d3 = s.d3(torch.cat([s.u3(b), e3], 1)); d2 = s.d2(torch.cat([s.u2(d3), e2], 1))
        return s.out(s.d1(torch.cat([s.u1(d2), e1], 1)))


def pad16(x):  # H, W must be divisible by 8
    h, w = x.shape[-2:]
    return nn.functional.pad(x, (0, (-w) % 8, 0, (-h) % 8)), h, w


def predict(model, img, dev="cpu"):
    model.eval()
    with torch.no_grad():
        x, h, w = pad16(torch.from_numpy(img)[None, None].to(dev))
        return (torch.sigmoid(model(x))[0, 0, :h, :w] > 0.5).cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--root", required=True)
    p.add_argument("--out", default="results/unet.pt"); p.add_argument("--epochs", type=int, default=15)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = [], []
    for fl in sorted(glob.glob(f"{a.root}/**/*_flair.nii*", recursive=True))[:30]:
        sg = fl.replace("_flair", "_seg")
        v, m = load_volume(fl), load_volume(sg) > 0
        for k in range(40, 120, 2):
            X.append(normalize(np.rot90(v[:, :, k]))); Y.append(np.rot90(m[:, :, k]).astype(np.float32))
    X, Y = torch.tensor(np.array(X))[:, None], torch.tensor(np.array(Y))[:, None]
    n = int(0.85 * len(X)); model = UNet().to(dev); opt = torch.optim.Adam(model.parameters(), 1e-3)
    bce = nn.BCEWithLogitsLoss()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, 16):
            b = perm[i:i + 16]; x, h, w = pad16(X[b].to(dev)); y = pad16(Y[b].to(dev))[0]
            loss = bce(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
        print("epoch", ep + 1, "loss", float(loss))
    os.makedirs(os.path.dirname(a.out), exist_ok=True); torch.save(model.state_dict(), a.out)
