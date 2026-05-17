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
- `manifests/`: selected qualitative-case manifests with sanitized relative provenance notes.

## Data

The paper uses public polyp segmentation datasets:

- Kvasir-SEG
- CVC-ClinicDB
- CVC-ColonDB
- CVC-300
- ETIS-LaribPolypDB
- BKAI-IGH-NeoPolyp

Place data under:

```text
data/paper8_10/
  Kvasir-SEG/
  CVC-ClinicDB/
  CVC-ColonDB/
  CVC-300/
  ETIS-LaribPolypDB/
  BKAI-IGH-NeoPolyp/
```

Dataset files are not redistributed in this repository. Please follow the licenses and access terms of each original dataset.

## Installation

```bash
conda create -n bdkd python=3.13 -y
conda activate bdkd
pip install -r requirements.txt
```

The experiments were developed with PyTorch and CUDA. Exact hardware-dependent throughput can vary by GPU, driver, and AMP settings.

## Training

The main runner is:

```bash
python scripts/paper10_bdkd_shortpilot.py \
  --out-root runs/paper10_bdkd \
  --teacher-ckpt checkpoints/teacher_locked.pth
```

The teacher checkpoint and trained model weights are not stored in Git. If released separately, place them under `checkpoints/` and keep the same file names used in the config.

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

Some qualitative figure source images and model probability maps are not redistributed here because they are derived from dataset files and checkpoints. The included manifests identify the selected cases and model sources in a sanitized form.

## Citation

If you use this code, please cite the corresponding paper once available.

## License

This repository is released under the MIT License.
