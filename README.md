# BDKD-Net

Code and source materials for the paper:

**Boundary-Aware Knowledge Distillation for Efficient Real-Time Polyp Segmentation**

BDKD-Net trains a compact polyp segmentation student with response-level knowledge distillation, boundary-band probability distillation, and auxiliary dense detail feature alignment. The teacher and distillation losses are used only during training; inference uses the compact student alone.

## Repository contents

- `models/`: BDKD-Net modules, lightweight decoder, and EGFR-style decoder blocks used by the student/teacher runners.
- `scripts/`: main BDKD training/evaluation runner.
- `tools/`: ablation, lightweight baseline, figure-asset, and figure/table generation utilities.
- `configs/`: public reproduction configuration template.
- `tables/`: source CSV files and LaTeX table files used in the manuscript.
- `figures/`: manuscript figure PDFs.
- `manifests/`: selected qualitative-case records with sanitized relative source notes.

## Data

The paper uses public polyp segmentation datasets. Dataset files are not redistributed in this repository. See `DATASETS.md` for source links, access notes, and the expected local folder layout.

## Installation

```bash
conda create -n bdkd python=3.13 -y
conda activate bdkd
pip install -r requirements.txt
```

The experiments were developed with PyTorch and CUDA. Exact hardware-dependent throughput can vary by GPU, driver, and AMP settings. See `ENVIRONMENT.md` for the reference setup used by the released scripts.

## Training

The main runner is:

```bash
python scripts/paper10_bdkd_shortpilot.py \
  --out-root runs/paper10_bdkd \
  --teacher-ckpt checkpoints/teacher_locked.pth
```

The teacher checkpoint and trained model weights are not stored in Git. See `CHECKPOINTS.md` for the expected checkpoint names and release/request policy.

## Ablation and baselines

```bash
python tools/paper10_combo_ablation.py
python tools/paper10_train_midlight_baselines.py
python tools/paper10_train_extra_lightweight_baselines.py
```

These scripts use the same public dataset layout and write CSV-first outputs under `runs/`.

## Figure and table assets

Manuscript source values are included under `tables/`. Figure PDFs are included under `figures/` for traceability. The figure-building script is provided as:

```bash
python tools/build_paper10_final_figures.py
```

Tables, Fig. 2, and the external-dataset heatmap can be rebuilt from the released CSV files. Fig. 1 and qualitative boundary figures require source images, masks, and model probability maps derived from the public datasets and trained checkpoints; these derived image assets are not redistributed in Git. The included selected-case records identify the cases and model sources in a sanitized form.

## Citation

If you use this code, please cite the corresponding paper once available.

## License

This repository is released under the MIT License.
