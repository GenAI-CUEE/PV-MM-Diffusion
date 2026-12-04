# Porting notes

How this re-implementation maps the PV-MM-Diffusion paper (Huang et al., *Applied Energy* 413 (2026)
127816; "the paper") onto code, every value the paper does not state, every deliberate deviation, and how
this release was assembled from the code that trained the released model. The authors' code has not been
published, so everything here was built from the paper's text, equations, algorithms and tables.

## How the code was assembled

- **Base code.** PVMM's architecture builds on MM-Diffusion (paper §2.4), whose code is public (MIT). Ten
  of its files are copied **byte-identical** into `models/PVMM_utils/mm_diffusion/` (commit `7250222`;
  md5 of each in `models/PVMM_utils/VENDORED_FROM.txt`). None of them is edited: PVMM's changes are applied
  from outside, in `models/PVMM_utils/__init__.py`, `pvmm_net.py` and `pvmm_diffusion.py`.
- **Copied, not rewritten.** The model, data and sampling code was copied from the research code that
  trained and evaluated the released model, then edited for the release. The edits are limited to import
  paths, file locations, command-line paths (`--cache-dir`, `--data-folder`), removal of a guard module that
  only protected the authors' other repositories, and comments that cited internal documents. No line that
  computes anything was changed. The research files that produced the released checkpoint had these md5s
  (from the run's own manifest): `PVMM.py` 59605448…, `PVMM_utils/__init__.py` 5721cee8…,
  `pvmm_net.py` 9b87bc4d…, `pvmm_diffusion.py` 4b7a25dc…, `pvmm_data.py` 0645fb09….
- **Authored for the release:** `eval/metrics.py` (the CRPS function, copied from the evaluation pipeline
  unchanged), the `in_clean` rule in `dataloader/build_cache.py` (derived from the split lists instead of a
  separate file; it flags exactly the same windows), the skip of test windows missing from a re-issued
  dataset (`eval/sample.py`), and the documentation.
- **Verification, on the authors' machine:**
  - `dataloader/build_cache.py` rebuilds the frame store byte-identical to the one the model was trained on
    (`frames_uint8.npy`, `frames_meta.npz`; every array of `windows.npz` equal).
  - `configs/pvmm_sirta_c64.yaml` equals the configuration stored in the released checkpoint in every
    network, diffusion, placeholder, sampler and training value.
  - `eval/sample.py` with the released checkpoint reproduces the stored samples of the final test
    **bit for bit** (GHI, PV values and generated frames) on the windows checked, with
    `--block 10 --microbatch 5`, the layout the final test used.
  - `tests/test_pvmm.py` passes (see "Tests").

## The method, element by element

| Paper | Implementation |
|---|---|
| Joint forward/reverse process (§2.3, Eqs. 7–9, Alg. 1): history `S⁰⁻⁷, P⁰⁻⁷` fixed, noise only on futures `S⁸⁻¹⁵, P⁸⁻¹⁵`; one denoiser predicts both noises; loss = sum of the two ε-MSEs | MM-Diffusion is unconditional (it noises everything). New code: `x_t = m·q_sample(x₀) + (1−m)·x₀` with m = 1 on frames 8–15, and a **masked** MSE over future positions only (`pvmm_diffusion.noised_inputs`, `training_loss`) |
| Coupled U-Net, image branch (§2.4): 2D spatial + 1D temporal conv, spatial and temporal attention, four scales, attention at scales [2,3,4] | MM-Diffusion's video branch unchanged (`'2d+1d'` conv, attention at downsample factors 2, 4, 8 = scales 2–4); frames are never pooled |
| PV branch (§2.4): 1D conv + temporal attention, channels grow with depth, **no temporal downsampling** | MM-Diffusion's audio branch with C = 1 and length 16; see "PV branch" |
| RS-PV-MMA (§2.4, Eqs. 10–11, Table 6): cross-modal attention in random-shifted local windows [1, 4, 8] | MM-Diffusion's `CrossAttentionBlock` unchanged (windows 1, 4, 8, shift on); with 16 PV positions and 16 frames each frame has exactly one PV token. See "Upstream issue" |
| Empty-frame placeholder (§2.5, Eq. 12): per sample, p = 1/3 each: keep both, zero PV history, zero image history; image loss dropped in PV-only mode | `pvmm_diffusion.apply_placeholder`, `draw_modes`; see "Empty-frame placeholder" |
| Inference (Alg. 2): noise for both futures, DPM-Solver++, T = 1000; one seed = one paired future; 30 seeds | `pvmm_diffusion.ContextDPMSolver`, `initial_noise`; S = 30 per window in the final test; see "Sampler" |
| T = 1000, linear schedule (Table 5) | `get_named_beta_schedule("linear", 1000)`: β from 1e-4 to 0.02 (the β range is MM-Diffusion's; the paper says only "linear") |

## Values the paper does not state

Every value below comes from MM-Diffusion's launch script or code unless marked otherwise.

| Item | Value | Source |
|---|---|---|
| Channel multipliers | (1, 2, 3, 4) | MM-Diffusion; matches PVMM Fig. 3 (C, 2C, 3C, 4C) |
| Base width C | **64** | deviation, see below (MM-Diffusion uses 128) |
| Res blocks per scale | 2 | MM-Diffusion; PVMM text: two PV-MM blocks per scale |
| Attention | 64 channels per head | MM-Diffusion |
| Dropout | 0.1 | MM-Diffusion |
| Normalisation | scale-shift (FiLM), res-block up/down sampling (image branch only) | MM-Diffusion |
| Learned variance | no (ε-prediction, fixed large variance) | MM-Diffusion |
| Optimiser | AdamW, weight decay 0, learning rate 1e-4 constant | MM-Diffusion |
| Batch | 4 | MM-Diffusion's per-GPU batch; here the only GPU, see "Compute" |
| EMA | 0.9999; **evaluation uses the EMA weights** | MM-Diffusion |
| Precision | bf16 autocast | chosen; MM-Diffusion uses fp16 with loss scaling |
| Timestep sampling | uniform | MM-Diffusion |
| PV channels | 1 (GHI as a clear-sky index, see "PV target") | chosen: SIRTA has one irradiance series |
| PV conv dilation | 1 | paper Fig. 3b: plain 1D convolution |
| PV temporal attention | at downsample factors 2, 4, 8 | chosen: the paper's "temporal attention" at the same scales as the image branch |
| Window shift at sampling | on, seeded per network evaluation | chosen, see "Sampler" |
| Solver | DPM-Solver++ single-step, order 3, logSNR spacing | single-step from the paper (Table 5 caption); order and spacing from MM-Diffusion's own single-step call |
| Training seed | 2026 | chosen |

## Deliberate deviations from the paper

1. **Width C = 64.** The paper does not state the width; MM-Diffusion's 128 does not fit comfortably on the
   12 GB GPU used. 35,897,476 parameters.
2. **50 sampling steps instead of 60.** 50 network evaluations (single-step order 3: 16 third-order and one
   second-order update). The paper's own ablation on SKIPP'D (Table 7) reports CRPS 2.21 at 50 steps against
   1.92 at 60, so this may handicap the model; its effect on SIRTA has not been measured.
3. **One GPU, batch 4.** The paper trains 100k steps on 8× RTX 3090 (43.06 h, Table 1) but does not state
   its batch size. If it used MM-Diffusion's 4 per GPU on 8 GPUs, this run saw about one eighth of its
   training samples (100k × 4 = 400k windows); that ratio is an assumption, not a stated fact.
4. **All-sky training data.** The paper trains and tests on cloudy samples (p. 9; SKIPP'D split). This
   model trains on every regular window of the training list, in all weather, and is evaluated on all
   weather.
5. **Irradiance, not PV power, and a different site.** SIRTA (Palaiseau, France), GHI in W/m², 64×64 sky
   images every 2 min, 8 + 8 frames (the paper's 16-frame window at Δt = 2 min is kept exactly).

Everything else follows the paper. The final model is the 100k-step checkpoint, as in the paper (Table 1);
no checkpoint was selected on validation or test scores.

## PV target

The PV branch forecasts a bounded clear-sky index: `k_f = clip(I / max(I_clr, 50), 0, 2)`, fed to the
network as `k_f − 1 ∈ [−1, 1]`, and decoded as `Î = (x̂ + 1) · max(I_clr, 50)` with I_clr **of the target
time**, which is known in advance (`models/PVMM_utils/pvmm_data.py`). The floor of 50 W/m² keeps the index
bounded at low sun (with a floor of 1, 6.5 % of training rows exceed k = 2); with this floor only 0.07 % are
clipped. The paper recommends scaling PV by capacity or clear-sky power when moving sites (limitations section).

`I_clr` in the dataset is pvlib's Ineichen clear-sky GHI with its monthly Linke-turbidity climatology
(ratio 1.000 on the 12 smoothest clear days). Measured GHI on those days is 4–5 % above it at solar elevation
above 20°, and 12.5 % above at 10–20°, so k > 1 is common (34 % of training rows with I_clr ≥ 50). This
affects every clear-sky-index model alike.

## PV branch

MM-Diffusion's audio branch is built for 25,600-sample waveforms. Three changes are applied to the built
network (`pvmm_net.build_net`), without editing the vendored file:

- **No PV down/upsampling.** Every res block's stride-4 PV pooling and upsampling becomes the identity.
  The paper requires it, and so does the code: the cross-attention uses `int(l / f)` PV tokens per frame,
  which is 1 at l = f = 16 and 0 after a pool.
- **PV conv dilation** `2**(k % 10)` (up to 512, which on 16 positions reaches only zero padding) is replaced
  by `Network.pv_dilations`; the released configuration uses 1, the paper's plain 1D convolution.
- **PV temporal attention** is switched on at downsample factors 2, 4, 8 (MM-Diffusion's launch has it off).

## Empty-frame placeholder

The dropped history is replaced by the literal zero tensor in network input space, as the paper says
("zero tensor", §2.5, Alg. 2). In that space 0 is a valid value — a mid-grey image, or k_f = 1 (clear sky) —
not a "missing" marker; the network can tell a zeroed history from a real one only by its lack of temporal
variation. A mode embedding would remove the ambiguity but would deviate from the paper, so none is used.

As in the paper's Eq. 12 and Alg. 1, PV-only training samples still pass the noised real **future** frames
through the network (only the image loss is dropped). At sampling in PV-only mode (`eval/sample.py --mode
pv_only`), those future frames start from noise. In the authors' tests on SIRTA, PV-only forecasts were much
worse than full-mode forecasts in variable and clear conditions; the paper evaluates on cloudy days only.

## Sampler

- **Clean context.** History frames of both modalities are set to their clean values in the initial noise,
  on every network input, in every x₀ prediction, and after every solver update, so they stay bit-identical
  (test 2). MM-Diffusion's own conditional sampler instead re-imposes a *noised* condition.
- **Thresholding order.** Dynamic thresholding (quantile 0.995, video only) computes its scale from the x₀
  prediction. The history positions of x₀ are known and the network is never trained there (masked loss),
  so they are imposed **before** the scale is computed. Computing the scale with the untrained history
  values (up to ~160) shrank the future frames towards grey in an early version of this port; that version
  was never used for any released number. PV is clamped to [−1, 1] without rescaling.
- **Seeds.** Sample `(instance_id, sample_index)` starts from its own noise, seed
  `20261005 + instance_id · 1000 + sample_index`, where `instance_id` is the minutes from 2023-01-01 00:00 to
  the window's first future frame. A run with more samples adds new blocks without changing earlier ones.
  The cross-attention window shift is seeded per network evaluation (777 + evaluation index), so it is the
  same for every sample, window and batch layout; consequently the samples of one window share their shift
  sequence and differ only through their initial noise.
- **Batch layout matters at the floating-point level.** `--microbatch` splits each network evaluation into
  smaller GPU batches; this changes results in the last bits, so `eval/sample.py` freezes it with the run.
  The final test used `--block 10 --microbatch 5`. The vendored solver breaks at batch 1, so blocks hold at
  least 2 samples.

## Upstream issue in MM-Diffusion

MM-Diffusion draws the cross-attention window shift with Python's `random` inside a block that is always
gradient-checkpointed, so the backward recompute uses a different shift from the forward pass (measured:
11 % relative gradient difference). Here the shift is drawn from torch's CPU RNG, which
`torch.utils.checkpoint` saves and restores (`pvmm_net.ShiftRNG`); with checkpointing on or off the
gradients are then equal (test 8). The mechanism is unchanged. The released configuration trains without
checkpointing, so it is unaffected either way.

## Data

- **Dataset.** Built by `preprocessing/` (copied from GenAI-CUEE/single-stage-joint-diffusion), read by
  `dataloader/build_cache.py`: `sirta_data_2023.csv` (`Datetime`, `I` = GHI, `Iclr`) joined with
  `sirta_image_2023.pickle` (`LocalDatetime`, `h5img`, 64×64 RGB). 134,306 frames, Europe/Paris local time.
- **Regular windows only.** A window is indexed only if its 16 frames are exactly 2 min apart, so no window
  spans a night or a skipped frame (128,592 windows; 102,913 of the training list).
- **Split lists share days.** The shipped lists split each month chronologically, so 11 of the 43 test days
  also contribute training windows. PVMM is evaluated on `splits/sirta_2023/test_clean_1754.csv`: the
  1,998-window matched subset minus its 233 windows on those days and 11 irregular windows; 32 days, none
  seen in training. See `splits/sirta_2023/README.md`.
- **Re-issued data.** SIRTA re-issued its 2023 irradiance files in February 2025; a dataset built from
  today's files lacks 73 of the 1,754 windows (`test_clean_1754_rebuild_excluded.csv`). `build_cache.py`
  warns and `eval/sample.py` skips them. Because only regular windows are indexed, no remaining window is
  shifted onto different frames.

## Compute

Training: one RTX 3060 (12 GB), 100,000 steps in 78.7 h (mean 2.83 s/step, 2.4–2.7 s/step when the GPU was
not shared with desktop programs), peak 8.4 GB allocated, no NaN. Releasing the CUDA caching allocator every
50 steps (`Training.empty_cache_every`) avoids a slowdown on Windows, where the process otherwise spilled into
shared GPU memory. Sampling: about 58–64 s per block of 10 samples at 50 network evaluations, i.e. about
3 minutes per window at S = 30 (1,754 windows ≈ 94 h).

## Tests

`tests/test_pvmm.py` (CUDA GPU and the frame store required):

1. shapes of both modalities; PV length and frame count 16 at every res block (no temporal downsampling)
2. history bit-identical after forward noising, after every DDPM step and after every DPM-Solver++ step
3. loss unchanged when history predictions are perturbed (all three modes); future perturbations change it
4. placeholder mode frequencies (1/3 ± 0.01 over 30k draws), exact zeros, image loss 0 in PV-only mode
5. DPM-Solver++ (60 evaluations) and DDPM (1,000 steps) recover a toy Gaussian's mean and spread
6. (`--overfit`) the loss on one batch of 4 real windows falls by more than 90 %
7. the same (instance_id, sample_index) reproduces a sample bit for bit; different indices differ
8. gradient checkpointing replays the window shift and dropout (gradients equal with and without)

`tests/test_resume.py` trains 200 steps continuously and 100 + resume + 100 in separate processes and checks
the per-step losses agree to numerical precision.

## Scope

Included: the PVMM model, its training and sampling code, data preparation and the evaluation window lists.
Not included: the authors' experiment, diagnostic and plotting scripts, the baselines PVMM was compared with,
the stored forecasts, and evaluation reports.
