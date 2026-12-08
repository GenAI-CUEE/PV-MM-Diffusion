# Model weights

The trained PVMM checkpoint is hosted externally (it is too large for git):

**Download: [pvmm_sirta_c64_step100000.pth](https://drive.google.com/file/d/1rWaK2569nyMR1YttvQg-RI-y6sB6L_Ir/view?usp=sharing)**
(Google Drive, 576 MB)

Download it into this directory, either from the link above in a browser or from the repository root with

    pip install gdown
    gdown 1rWaK2569nyMR1YttvQg-RI-y6sB6L_Ir -O weights/pvmm_sirta_c64_step100000.pth

`CHECKSUMS.tsv` lists its SHA-256, its size in bytes and the training step; verify a download (from this
directory) with

    sha256sum -c <(awk -F'\t' 'NR>1 {print $3"  "$5}' CHECKSUMS.tsv)

## What the file contains

`pvmm_sirta_c64_step100000.pth` is the checkpoint written by `train.py` after 100,000 steps of the
configuration in `../configs/pvmm_sirta_c64.yaml` (35,897,476 parameters). It is a `torch.save` dictionary with

| Key | Contents |
|---|---|
| `net` | raw (non-averaged) weights |
| `ema` | EMA weights (rate 0.9999); **evaluation uses these** (`eval/sample.py --weights ema`) |
| `opt`, `rng`, `step` | optimizer state, every random-number-generator state and the step, so training can resume |
| `cfg` | the configuration the run was trained with |

The model is the final 100k checkpoint, as in the paper (Table 1); no checkpoint was selected on test or
validation scores.

Load it with `weights_only=False` (it stores numpy RNG state); only load checkpoints from a source you trust.

## Licensing

The weights were trained from scratch for this work and are released under the same licence as the code
(see `../LICENSE`).
