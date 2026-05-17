# Environment

The reference public setup is:

```text
Python: 3.13+
PyTorch: 2.10+
CUDA: 12 series
```

Install dependencies with:

```bash
conda create -n bdkd python=3.13 -y
conda activate bdkd
pip install -r requirements.txt
```

The released requirements are intended for the public code package. Throughput values in the paper depend on GPU, driver, CUDA version, AMP settings, warm-up policy, and input size. The reported FPS values were measured for deployed student inference only and do not include teacher computation.

## Quick Import Check

```bash
python - <<'PY'
import torch
import timm
import cv2
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
print("timm", timm.__version__)
print("opencv", cv2.__version__)
PY
```

## Notes

- Dataset files should be placed under `data/` and are ignored by Git.
- Checkpoints should be placed under `checkpoints/` and are ignored by Git.
- Manuscript source values are in `tables/`.
