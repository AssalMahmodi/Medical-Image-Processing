# Medical Image Processing

A Python project that applies classical and deep-learning methods to brain MRI volumes (NIfTI format) for three tasks: **denoising**, **tumour segmentation** and **image registration**. Each task compares several algorithms using both quantitative metrics and visual results.

## Dataset

[BraTS 2020](https://www.kaggle.com/) (Kaggle): multi-modal brain MRI (T1, T1ce, T2, FLAIR) with 155 axial slices per volume and expert tumour masks. The dataset is not included in this repo. Download it and place one or two patients in a `data/` folder. All analysis uses the 40 middle slices.

## Project structure

```
.
├── common.py                # NIfTI loading, slice selection, normalisation
├── denoise/
│   ├── denoise_lib.py       # noise model, methods, metrics
│   ├── denoise_train.py     # compares methods on 40 middle slices
│   └── Denoise_Test.py      # denoises TestNoise.nii
├── segment/
│   ├── segment_lib.py       # classical segmentation methods, Dice, IoU
│   ├── unet.py              # small 2D U-Net
│   ├── segment_train.py     # compares methods on 40 middle slices
│   └── Segment_Test.py      # segments TestSegment.nii
├── register/
│   └── register.py          # Translation, Affine, B-spline (SimpleITK)
├── results/                 # output images and metric files
├── requirements.txt
└── README.md
```

## Tasks and methods

| Task | Methods | Metrics |
|---|---|---|
| Denoising (synthetic Rician noise) | Median, Gaussian, Bilateral, Non-local means, TV, BM3D | PSNR, SSIM |
| Segmentation (whole tumour) | Multi-Otsu, K-means, Region growing, Watershed, Chan-Vese, U-Net | Dice, IoU |
| Registration (optional) | Translation, Affine, B-spline | NCC, mutual information |

- **Denoising:** noise is added to clean FLAIR slices, each method is applied, and results are compared with the clean image. The noise level is estimated per image (Immerkaer's method).
- **Segmentation:** classical methods work on intensity only; the U-Net is a small baseline trained on FLAIR slices. Predictions are compared with the BraTS ground-truth masks.
- **Registration:** slices 50-52 of a T1 volume are registered to slices 60-62 of a T2 volume.

## Installation

```bash
pip install -r requirements.txt
```

Main libraries: numpy, scipy, nibabel, scikit-image, scikit-learn, SimpleITK, bm3d, torch (U-Net only).

## Usage

```bash
# Denoising
python denoise/denoise_train.py --clean data/flair.nii --out results/denoise

# Segmentation (U-Net is optional)
python segment/unet.py --root data/BraTS2020 --out results/unet.pt
python segment/segment_train.py --img data/flair.nii --mask data/seg.nii --unet results/unet.pt

# Registration
python register/register.py --fixed data/t1.nii --moving data/t2.nii

# Test scripts (read a NIfTI file from a folder, save result + per-slice metrics there)
python denoise/Denoise_Test.py --dir "C:\Hamrah\Noise" --method NLM
python segment/Segment_Test.py --dir "C:\Hamrah\Segment" --method KMeans
```

## Outputs

Each script writes to `results/`:
- PNG images of every method for every slice
- `per_image_metrics.txt`: metrics for each image
- `summary.txt`: mean metrics per method
- `visual_comparison.png`: side-by-side comparison

## Results

Fill in after running (numbers from `results/*/summary.txt`):

| Method | Mean PSNR (dB) | Mean SSIM |
|---|---|---|
| Noisy input | | |
| NLM | | |
| BM3D | | |

| Method | Mean Dice | Mean IoU |
|---|---|---|
| K-means | | |
| U-Net | | |

## References

- Dabov et al., *Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering*, IEEE TIP, 2007 (BM3D)
- Buades et al., *A Non-Local Algorithm for Image Denoising*, CVPR, 2005 (NLM)
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI, 2015
- Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*, IEEE TMI, 2015
