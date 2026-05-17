# Reproducibility Notes

## Environment

Install the Python dependencies:

```bash
conda create -n bdkd python=3.13 -y
conda activate bdkd
pip install -r requirements.txt
```

## Dataset layout

The training and evaluation scripts expect:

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

If a dataset distribution uses different folder names, either adapt the local folder layout or update the dataset tuple in the relevant script.

## Main BDKD run

```bash
python scripts/paper10_bdkd_shortpilot.py \
  --out-root runs/paper10_bdkd \
  --teacher-ckpt checkpoints/teacher_locked.pth
```

The paper reports a locked multi-seed evaluation. The public repository provides the executable code and source tables; large checkpoints are expected to be distributed separately or regenerated.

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

The final manuscript figure PDFs are in `figures/`. Figure manifests are in `manifests/`.

## Notes

- Dataset files are not redistributed.
- Large trained checkpoints are not tracked by Git.
- Throughput values depend on GPU, CUDA version, AMP settings, and batch configuration.
