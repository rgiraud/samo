# SAMO — Superpixels from Object Segmentation

![Overview of the SAMO method](samo_img.png)

Official code companion to the paper:

> **Superpixel Segmentation: A Long-Lasting Ill-Posed Problem**
> Rémi Giraud, Michaël Clément — arXiv:2411.06478, 2025
> [https://arxiv.org/abs/2411.06478](https://arxiv.org/abs/2411.06478)

The full paper is available on [arXiv](https://arxiv.org/abs/2411.06478).

## Overview

This repository contains a simple method for superpixel segmentation built on top
of an **object segmentation prior**. Rather than designing a dedicated superpixel
model, we show that competitive superpixels can be obtained by combining a
pretrained **Segment Anything Model (SAM)** with **maskSLIC**, in three steps
(Fig. 12 of the paper):

1. **Object proposals** — SAM (default ViT-H weights) segments the image using a
   uniform grid of foreground points (32 × 32 by default).
2. **Processing into a partition** — overlapping / superfluous objects and
   unlabeled regions are turned into a proper image partition: small objects are
   filtered by area, overlaps greedily removed by increasing area, morphological
   opening separates large background from thin boundaries (artefacts).
3. **Object-level superpixels** — maskSLIC is applied *independently within each
   region*, with a number of superpixels proportional to the region area.
   Remaining unlabeled pixels are assigned to the most similar neighboring
   superpixel (color + centroid nearest neighbor), followed by an enforce-
   connectivity step to guarantee a valid partition.

The result is a superpixel segmentation whose boundaries align with the object
prior (including thin structures) while keeping regular superpixels inside each
object. It also enables an ablation over regularity and the number of SAM input
points.

## Repository structure

| File | Role |
|---|---|
| `sam_segment_preprocessing.py` | Steps 1–2: SAM segmentation, filtering, overlap removal, artefact extraction → object label map (`.npy`). |
| `mask_slic_objects.py` | Step 3: maskSLIC per object, artefact reassignment, connectivity enforcement, evaluation-ready label maps. |
| `utils.py` | Helpers: onehot ↔ label map, maskSLIC, object filtering, connected components, nearest-neighbor merging, label reordering. |
| `dataset.py` | PyTorch `Dataset` loader for BSDS-style datasets (images + optional `.mat` ground truths). |
| `requirements.txt` | Python dependencies. |
| `samo_img.png` | Illustration of the method. |

## Installation

```bash
git clone <REPO_URL>
cd deepsp
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

You also need the **SAM ViT-H checkpoint** (`sam_vit_h_4b8939.pth`). Download it
from the [Segment Anything repository](https://github.com/facebookresearch/segment-anything#model-checkpoints)
and update `sam_model_path` in `sam_segment_preprocessing.py` to point to it.

## Usage

The scripts currently operate on BSDS-style datasets with the following layout:

```
BSDS/data/images/test/*.jpg
BSDS/data/groundTruth/test/*.mat
```

and expect an external folder of datasets for the other experiments:

```
../SP_NEW/data/{BSD_sp_noise,KITTI,NYUV2,SBD,SUNRGBD}/images/test/*
```

1. **Generate the SAM object prior.** In `sam_segment_preprocessing.py`, set
   `DATASET`, `sam_model_path`, and `points_mode` (`grid` or `gt_center`), then:

   ```bash
   python sam_segment_preprocessing.py
   ```

   Label maps are saved as `results/<DATASET>/sam_label_maps/<image>_<n_sp>.npy`.

2. **Convert to superpixels.** In `mask_slic_objects.py`, set `DATASET` and
   `points_mode` consistently, adjust the superpixel counts
   (`np_range`) and compactness values, then:

   ```bash
   python mask_slic_objects.py
   ```

   Outputs are saved to `results/<DATASET>/mask_slic_sam/` (label maps and, for
   the `gt_center` mode, boundary visualizations as `.png`).

> Note: the scripts contain dataset-specific paths as constants near the top of
> each file; edit these to match your local data location before running.

## Dependencies

See [`requirements.txt`](requirements.txt): `numpy`, `opencv-python`,
`scikit-image`, `scipy`, `segment-anything`, `torch`, `torchvision`.

## Citation

If you use this code, please cite:

```bibtex
@misc{giraud2025superpixelsegmentationlonglastingillposed,
      title={Superpixel Segmentation: A Long-Lasting Ill-Posed Problem},
      author={Rémi Giraud and Michaël Clément},
      year={2025},
      eprint={2411.06478},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2411.06478},
}
```

## License

This project is released under the MIT License — see [`LICENSE`](LICENSE).
