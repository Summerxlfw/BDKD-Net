# Checkpoint Policy

Large trained checkpoint files are not tracked in this Git repository.

## Expected Checkpoint Names

The public training runner expects a frozen teacher checkpoint path such as:

```text
checkpoints/teacher_locked.pth
```

When reproducing the manuscript experiments from trained weights, use the same local folder convention:

```text
checkpoints/
  teacher_locked.pth
  full_bdkd_partialconv3.pth
  bdkd_no_detail_adapter.pth
  lraspp_mv3_large_seed42.pth
```

Exact filenames may be adjusted in the configuration or command-line arguments.

## Availability

- Checkpoints are excluded from Git to avoid large binary files in the source repository.
- The released code can be used to regenerate checkpoints from the public datasets.
- Trained weights can be requested from the corresponding author for non-commercial research use.
- If a journal or reviewer requires hosted binary weights, the weights should be deposited separately using a release or archival service rather than committed directly to Git.

## Figure Reproduction Note

Quantitative tables and CSV-backed figures can be rebuilt from the released source tables. Qualitative figures require trained-model probability maps in addition to the original public dataset images and masks.
