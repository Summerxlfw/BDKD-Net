# Reproducibility Notes

This repository provides the public code, manuscript source tables, released figure files, and utilities for BDKD-Net. The short public runner is intended as an executable smoke/short-pilot path for checking the code and data layout. The manuscript numbers are reported from the locked multi-seed evidence tables included in `tables/`.

## Environment

Install the Python dependencies:

```bash
conda create -n bdkd python=3.13 -y
conda activate bdkd
pip install -r requirements.txt
```

## Dataset layout

Dataset files are not redistributed in Git. Obtain the public datasets from their original providers and place them under:

```text
data/paper8_10/
  Kvasir-SEG/
    images/
    masks/
  CVC-ClinicDB/
    images/
    masks/
  CVC-ColonDB/
    images/
    masks/
  CVC-300/
    images/
    masks/
  ETIS-LaribPolypDB/
    train/images/
    train/masks/
  BKAI-IGH-NeoPolyp/
    images/
    masks/
```

If a dataset distribution uses different folder names, either adapt the local folder layout or update the dataset tuple in the relevant script. See `DATASETS.md` for dataset source and access notes.

## Main BDKD run

```bash
python scripts/paper10_bdkd_shortpilot.py \
  --out-root runs/paper10_bdkd \
  --teacher-ckpt checkpoints/teacher_locked.pth
```

This command checks the released training path and expected checkpoint interface. The paper reports a locked multi-seed evaluation; large teacher/student checkpoints are not tracked by Git and are expected to be regenerated or obtained separately as described in `CHECKPOINTS.md`.

## KD ablation

```bash
python tools/paper10_combo_ablation.py
```

The manuscript Table 2 is generated from `tables/paper10_kd_ablation_8row.csv`.

## Baseline runs

```bash
python tools/paper10_train_midlight_baselines.py
python tools/paper10_train_extra_lightweight_baselines.py
```

## Tables and figures

Source values used for the paper tables are in:

```text
tables/paper10_writing_master_results.csv
tables/paper10_kd_ablation_8row.csv
tables/kd_loss_breakdown.csv
```

The final manuscript figure PDFs are in `figures/`. Selected-case records are in `manifests/`.

The following assets can be rebuilt from released CSV files:

- Table 1 and Table 2 source values.
- Fig. 2 accuracy-compute scatter.
- Fig. 4 external-dataset Dice heatmap.

The following assets require dataset images, masks, and trained-model prediction maps:

- Fig. 1 method visual source image panels.
- Fig. 3 qualitative boundary grid.
- Supplementary qualitative boundary comparisons.

## Notes

- Dataset files are not redistributed.
- Large trained checkpoints are not tracked by Git.
- Throughput values depend on GPU, CUDA version, AMP settings, and batch configuration.
