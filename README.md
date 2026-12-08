# PV-MM-Diffusion on SIRTA: an unofficial re-implementation

Code and trained weights for a re-implementation of

> J. Huang, B. Shao, Y. Ke, Y. Gao and S. Mazzoni. *PV-MM-diffusion: An end-to-end multi-modal diffusion
> model for ultra-short-term probabilistic photovoltaic forecasting.* Applied Energy 413 (2026) 127816.

trained on the SIRTA observatory's 2023 sky images and global horizontal irradiance (GHI).

**This is not the authors' code.** The paper's code has not been published; this repository re-implements the
method from the paper's text, equations, algorithms and tables, on top of the public MM-Diffusion code the
paper builds on. It is not endorsed by the paper's authors. Every value the paper does not state, and every
deliberate deviation, is listed in `PORTING_NOTES.md`.

PV-MM-Diffusion forecasts the next eight sky images and the next eight irradiance values together, in one
conditional diffusion process over both modalities, from eight past sky images and eight past irradiance
values at two-minute cadence (a 16-minute horizon). One sampling run gives one paired future (images and
irradiance); repeated runs give the predictive distribution. The same network also serves the image-only
and irradiance-only input modes through the paper's empty-frame placeholder.

## The model

  - [x] **PV-MM-Diffusion** - PV-MM-diffusion: An end-to-end multi-modal diffusion model for ultra-short-term probabilistic photovoltaic forecasting [[Applied Energy 2026]](https://www.sciencedirect.com/journal/applied-energy) [[Code]](models/PVMM.py) [[Config]](configs/pvmm_sirta_c64.yaml)
  - Built on **MM-Diffusion** - MM-Diffusion: Learning Multi-Modal Diffusion Models for Joint Audio and Video Generation [[CVPR 2023]](https://arxiv.org/abs/2212.09478) [[Code]](https://github.com/researchmm/MM-Diffusion), vendored unchanged in [models/PVMM_utils/mm_diffusion/](models/PVMM_utils/mm_diffusion/)

| | Paper | This release |
|---|---|---|
| Data | SKIPP'D, PV power (kW), cloudy samples | SIRTA 2023, GHI (W/m²), all weather |
| Window | 8 + 8 frames at 2 min, 64×64 | same |
| Network | MM-Diffusion-based coupled U-Net | same; width C = 64 (35.9 M parameters) |
| Training | 100k steps, 8× RTX 3090 | 100k steps, batch 4, 1× RTX 3060 (78.7 h) |
| Sampler | DPM-Solver++, 60 steps | DPM-Solver++ single-step, **50** steps |
| Samples per forecast | 30 | 30 |

## What is here

| Path | Contents |
|---|---|
| `models/PVMM.py`, `models/PVMM_utils/` | the model: coupled U-Net (`pvmm_net.py`), conditional diffusion, placeholder and sampler (`pvmm_diffusion.py`), data encoding (`pvmm_data.py`), and the vendored MM-Diffusion code (`mm_diffusion/`, unchanged) |
| `train.py` | training, resumable bit for bit |
| `eval/sample.py`, `eval/metrics.py` | sampling forecasts for a list of windows, and scoring them (fair CRPS against smart persistence) |
| `dataloader/build_cache.py` | builds the frame store the training and sampling scripts read, from the dataset folder |
| `configs/pvmm_sirta_c64.yaml` | the configuration of the released model |
| `weights/` | download instructions and checksum for the trained weights ([Google Drive](https://drive.google.com/file/d/1rWaK2569nyMR1YttvQg-RI-y6sB6L_Ir/view?usp=sharing)); see `weights/README.md` |
| `examples/load_model.py` | how to load the checkpoint in Python and forecast one window |
| `preprocessing/` | fetches SIRTA's raw files and builds the dataset folder; see `preprocessing/README.md` |
| `splits/sirta_2023/` | the training, validation and test lists, and PVMM's 1,754-window clean test set; see `splits/sirta_2023/README.md` |
| `tests/` | implementation tests (conditioning, loss mask, placeholder, sampler, seeds, resume) |
| `requirements.txt` | the software environment |
| `LICENSE`, `NOTICE`, `LICENSES/` | the licence of this code, and the credits and licences of third-party code |
| `PORTING_NOTES.md` | how the paper was mapped onto code, every unstated value and deviation, and how this release was verified |

## Quick start

1. **Environment.** Python 3.10 or later. Install the PyTorch build that matches your CUDA version
   (https://pytorch.org/get-started/locally/), then `pip install -r requirements.txt`. Tested with
   torch 2.7.1 + CUDA 12.8 on one RTX 3060 (12 GB). Training and sampling need a CUDA GPU.
2. **Data.** SIRTA's data is not redistributed. **Follow `preprocessing/README.md`**: request FTP access from
   SIRTA, download the 2023 irradiance files and sky images (about 45 GB), run the build steps, then build
   PVMM's frame store:
   ```
   python dataloader/build_cache.py
   ```
   It reads `sirta_2023_image64-localtime_ICHP-daytime-dhi/` from the repository root and writes
   `outputs/pvmm/cache/` (about 1.6 GB).
3. **Weights.** Download the trained checkpoint
   ([Google Drive, 576 MB](https://drive.google.com/file/d/1rWaK2569nyMR1YttvQg-RI-y6sB6L_Ir/view?usp=sharing))
   into `weights/`, for example with
   ```
   pip install gdown
   gdown 1rWaK2569nyMR1YttvQg-RI-y6sB6L_Ir -O weights/pvmm_sirta_c64_step100000.pth
   ```
   and check it against its SHA-256 as described in `weights/README.md`.

All commands run from the repository root.

## Load the model in Python

`examples/load_model.py` shows how to load the checkpoint and draw forecasts:

```
python examples/load_model.py                                        # load and describe the checkpoint
python examples/load_model.py --cache-dir outputs/pvmm/cache \
    --key "2023-05-01 12:38:00" --samples 10                          # forecast one test window
```

The second command prints the measured GHI of the 8 future times next to the mean and 10th/90th percentiles of
the forecast samples (about a minute on an RTX 3060). In your own code, reuse its two functions:

```python
from examples.load_model import load_pvmm, forecast

net, diffusion, cfg, step = load_pvmm("weights/pvmm_sirta_c64_step100000.pth", weights="ema")
ghi_fc, frames_fc = forecast(net, diffusion, cfg, frames, ghi, iclr, samples=10)
# frames: uint8 (8, 64, 64, 3) past sky images; ghi: (8,) past GHI in W/m2;
# iclr: (16,) clear-sky GHI at the 8 past and 8 future times
# -> ghi_fc (10, 8) in W/m2, frames_fc uint8 (10, 8, 64, 64, 3)
```

The checkpoint is a `torch.save` dictionary (`net`, `ema`, `opt`, `rng`, `step`, `cfg`; see
`weights/README.md`), loaded with `weights_only=False`.

## Forecast and score the test set

```
python eval/sample.py --checkpoint weights/pvmm_sirta_c64_step100000.pth --weights ema \
    --cache-dir outputs/pvmm/cache --subset splits/sirta_2023/test_clean_1754.csv --samples 30 --block 10 --microbatch 5 \
    --out outputs/pvmm/test1754 --score
```

This draws 30 forecasts per window (three blocks of 10; about 3 minutes per window on an RTX 3060, so about
94 hours for all 1,754 windows) and stores every sample: the eight future GHI values and the eight generated
frames. The run is resumable: rerunning the same command skips finished blocks, and a run with a different
checkpoint, sampler, block layout, window list or code refuses to continue in the same folder. Use
`--limit N` to try the first N windows. `--score` writes the pooled fair CRPS of the samples and of smart
persistence (W/m², over windows × 8 lead times) to `score.json`, and per window to `crps_per_window.csv`.

`--block 10 --microbatch 5` is the layout the reported test used; with it, the released checkpoint and the
same frame store reproduce our samples bit for bit on the same hardware and software. Other layouts are valid
but change results in the last floating-point bits.

`--mode pv_only` forecasts with the image history replaced by the paper's empty-frame placeholder
(the paper's "PV → PV" mode); see `PORTING_NOTES.md`, "Empty-frame placeholder", before interpreting it.

**If your SIRTA download is recent,** your dataset lacks 73 of the 1,754 test windows (SIRTA re-issued its
2023 files in February 2025; `splits/sirta_2023/test_clean_1754_rebuild_excluded.csv`). The scripts report
and skip them.

## Training

```
python train.py --config configs/pvmm_sirta_c64.yaml --max-steps 100000
```

This trains on every regular window of the training list and writes checkpoints every 5,000 steps to
`outputs/pvmm/results/<run>/checkpoints/`, with the loss log in `stats/Train.csv` and a manifest of the
configuration, code and data. To continue an interrupted run, pass `--resume <checkpoint>`: weights, EMA,
optimizer, step and every random-number-generator state are restored, so the run continues exactly as if
uninterrupted. The released model is the 100,000-step checkpoint, evaluated with its EMA weights.

## Tests

```
python tests/test_pvmm.py          # conditioning, loss mask, placeholder, sampler, seeds, checkpointing
python tests/test_resume.py        # 200 steps vs 100 + resume + 100
```

Both need a CUDA GPU and the frame store (`PVMM_CACHE=<folder>` points the first at a frame store elsewhere).
The checks are listed in `PORTING_NOTES.md`, "Tests".

## Citation

Please cite the original paper, whose method this repository re-implements:

```bibtex
@article{huang2026pvmmdiffusion,
  author  = {Huang, J. and Shao, B. and Ke, Y. and Gao, Y. and Mazzoni, S.},
  title   = {{PV-MM-diffusion}: An end-to-end multi-modal diffusion model for ultra-short-term
             probabilistic photovoltaic forecasting},
  journal = {Applied Energy},
  volume  = {413},
  pages   = {127816},
  year    = {2026}
}
```

If you use this code, please also cite it (`CITATION.cff`), and MM-Diffusion, on which it builds:

```bibtex
@inproceedings{ruan2023mmdiffusion,
  author    = {Ruan, Ludan and Ma, Yiyang and Yang, Huan and He, Huiguo and Liu, Bei and Fu, Jianlong and
               Yuan, Nicholas Jing and Jin, Qin and Guo, Baining},
  title     = {{MM-Diffusion}: Learning Multi-Modal Diffusion Models for Joint Audio and Video Generation},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023}
}
```

## Licence

The code is licensed under the Apache License 2.0 (`LICENSE`). The vendored MM-Diffusion files are under the
MIT License, and `preprocessing/` and the split lists come from GenAI-CUEE/single-stage-joint-diffusion
(Apache License 2.0); both are listed in `NOTICE`, with full licence texts in `LICENSES/`.

## Data and acknowledgement

The sky images and irradiance measurements come from the SIRTA atmospheric observatory and are subject to its
data policy. The authors would like to acknowledge SIRTA for providing the data used in this study. Please cite:

Haeffelin, M., et al. (2005). SIRTA, a ground-based atmospheric observatory for cloud and aerosol research.
*Annales Geophysicae*, 23(2), 253–275. https://doi.org/10.5194/angeo-23-253-2005

## Contributors

This is part of the senior project *Understanding and Improving Diffusion-Based Ultra-Short-Term Solar Irradiance Forecasting from Sky Images* contributed by

- Chitpisit Pichaykitisin 6630061021
- Purin Manitchotpisit 6630263421
