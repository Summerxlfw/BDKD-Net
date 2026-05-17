# Dataset Access and Layout

BDKD-Net uses public polyp segmentation datasets. This repository does not redistribute original dataset images or masks. Please obtain each dataset from its original provider and follow the corresponding license and access terms.

## Datasets

| Dataset | Role in paper | Access note |
|---|---|---|
| Kvasir-SEG | training/development split | https://datasets.simula.no/kvasir-seg/ |
| CVC-ClinicDB | training/development split | https://polyp.grand-challenge.org/CVCClinicDB/ |
| CVC-ColonDB | external test | http://mv.cvc.uab.es/projects/colon-qa/cvc-colondb |
| CVC-300 | external test | http://adas.cvc.uab.es/endoscene |
| ETIS-LaribPolypDB | external test | https://polyp.grand-challenge.org/EtisLarib/ |
| BKAI-IGH-NeoPolyp | external test | https://www.kaggle.com/c/bkai-igh-neopolyp |

For manuscript evaluation, the external average Dice is computed over ColonDB, CVC-300, ETIS, and BKAI.

## Expected Local Layout

The released scripts expect the following local structure by default:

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
    images/
    masks/
  BKAI-IGH-NeoPolyp/
    images/
    masks/
```

Some public distributions use different folder names, such as `train/images` and `train/masks`. In that case, either adapt the local folder layout or update the dataset tuple in the relevant script.

## Split and Evaluation Notes

- Kvasir-SEG and CVC-ClinicDB are used for the fixed training/development split.
- ColonDB, CVC-300, ETIS, and BKAI are used only for external evaluation.
- Original images and masks are not committed to Git.
- Qualitative figures require the original dataset images, masks, and model prediction maps.
