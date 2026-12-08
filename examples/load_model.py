"""Example: load the released PVMM checkpoint and forecast one window.

    # 1. load the checkpoint and print what it contains (no dataset needed)
    python examples/load_model.py

    # 2. also forecast one window of the frame store and compare it with what was measured
    python examples/load_model.py --cache-dir outputs/pvmm/cache --key "2023-05-01 12:38:00" --samples 10

Run from the repository root. Download the checkpoint first (weights/README.md). Step 2 needs the frame store
written by dataloader/build_cache.py, and a CUDA GPU is strongly recommended: it takes about a minute on an
RTX 3060 and much longer on CPU.

`load_pvmm` and `forecast` are the two functions to reuse in your own code. `forecast` takes plain arrays
(8 past sky images, 8 past GHI values and the clear-sky GHI of all 16 times), so it also works on data that
does not come from the frame store.
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from models import PVMM  # noqa: E402
from models.PVMM_utils import pvmm_diffusion as D  # noqa: E402
from models.PVMM_utils.pvmm_data import CTX, FUT, WindowStore, instance_id, pv_decode, pv_encode  # noqa: E402

CHECKPOINT = os.path.join(ROOT, "weights", "pvmm_sirta_c64_step100000.pth")


def load_pvmm(path=CHECKPOINT, weights="ema", device="cuda"):
    """Load a PVMM checkpoint. Returns (net, diffusion, cfg, step).

    The file is a torch.save dictionary with keys
        net   raw weights            ema   EMA weights (what the reported results use)
        opt   optimizer state        rng   random-number-generator states   (only needed to resume training)
        step  training step          cfg   the configuration the run was trained with
    weights_only=False is required because `rng` holds numpy state: only load checkpoints you trust.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = PVMM.Model(cfg, device)                 # builds the network from cfg["PVMM"]["Network"]
    model.net.load_state_dict(ck[weights])          # "ema" or "net"
    net = model.net.eval().requires_grad_(False)
    return net, model.diffusion, cfg, ck["step"]


@torch.no_grad()
def forecast(net, diffusion, cfg, frames, ghi, iclr, samples=10, seed_id=0, device="cuda"):
    """Draw `samples` joint forecasts of the next 8 sky images and 8 GHI values (2-minute steps).

    frames  uint8 (8, 64, 64, 3)  the 8 past sky images, oldest first
    ghi     (8,)                  the 8 past GHI values, W/m2
    iclr    (16,)                 clear-sky GHI at the 8 past AND the 8 future times, W/m2
                                  (it scales the PV input and turns the forecast back into W/m2)
    seed_id                       any integer; with the same seed_id the same samples come back
                                  (eval/sample.py uses instance_id(key) of the window)
    Returns ghi_fc (samples, 8) in W/m2 and frames_fc uint8 (samples, 8, 64, 64, 3).
    """
    assert samples >= 2, "the vendored DPM-Solver needs a batch of at least 2"
    frames, ghi, iclr = np.asarray(frames), np.asarray(ghi, np.float64), np.asarray(iclr, np.float64)
    assert frames.shape == (CTX, 64, 64, 3) and ghi.shape == (CTX,) and iclr.shape == (CTX + FUT,)

    # network inputs: 16 frames (the 8 future ones are placeholders, the sampler overwrites them)
    video = np.zeros((CTX + FUT, 64, 64, 3), np.float32)
    video[:CTX] = frames.astype(np.float32) / 127.5 - 1.0                  # images in [-1, 1]
    pv = np.zeros(CTX + FUT, np.float32)
    pv[:CTX] = pv_encode(ghi, iclr[:CTX])                                  # clear-sky index - 1, in [-1, 1]
    video = torch.from_numpy(video.transpose(0, 3, 1, 2).copy())[None].repeat(samples, 1, 1, 1, 1).to(device)
    pv = torch.from_numpy(pv)[None, None].repeat(samples, 1, 1).to(device)

    s = cfg["PVMM"]["Sampler"]
    solver = D.ContextDPMSolver(D.AutocastNet(net, bf16=True), diffusion, video, pv)
    x_T = D.initial_noise([seed_id] * samples, list(range(samples)), device)
    x = solver.sample_singlestep(x_T, steps=s["steps"], order=s["order"], skip_type=s["skip_type"])

    pv_fc = x["audio"][:, 0, CTX:].float().cpu().numpy()                   # (samples, 8)
    ghi_fc = pv_decode(pv_fc, iclr[CTX:])                                  # back to W/m2 with future clear-sky GHI
    frames_fc = ((x["video"][:, CTX:].float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return ghi_fc, frames_fc.permute(0, 1, 3, 4, 2).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--weights", choices=["ema", "net"], default="ema")
    ap.add_argument("--cache-dir", help="frame store from dataloader/build_cache.py; without it, only load the model")
    ap.add_argument("--key", default="2023-05-01 12:38:00", help="window key = time of its first future frame "
                    "(a key_first_future value of splits/sirta_2023/test_clean_1754.csv)")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--out", help="optional .npz file to save the forecast in")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. load
    net, diffusion, cfg, step = load_pvmm(a.checkpoint, a.weights, device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"loaded {a.checkpoint}\n  step {step}, {a.weights} weights, {n_params:,} parameters, "
          f"width C = {cfg['PVMM']['Network']['model_channels']}, on {device}")
    if not a.cache_dir:
        print("pass --cache-dir to also forecast a window")
        return

    # 2. forecast one window of the frame store
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    store = WindowStore(a.cache_dir)
    if a.key not in store.pos:
        sys.exit(f"window {a.key!r} is not in {a.cache_dir}")
    w = store.window(store.pos[a.key])          # frames (16,64,64,3) uint8, I (16,), Iclr (16,), datetime (16,)
    ghi_fc, frames_fc = forecast(net, diffusion, cfg, w["frames"][:CTX], w["I"][:CTX], w["Iclr"],
                                 samples=a.samples, seed_id=instance_id(a.key), device=device)

    print(f"\nwindow {a.key}: issued at {w['datetime'][CTX - 1]}, GHI then {w['I'][CTX - 1]:.0f} W/m2")
    print(f"{'time':>8} {'measured':>9} {'mean':>7} {'p10':>7} {'p90':>7}   (forecast GHI, W/m2, {a.samples} samples)")
    p10, p90 = np.percentile(ghi_fc, [10, 90], axis=0)
    for h in range(FUT):
        print(f"{w['datetime'][CTX + h][11:16]:>8} {w['I'][CTX + h]:9.0f} {ghi_fc[:, h].mean():7.0f} {p10[h]:7.0f} {p90[h]:7.0f}")
    print(f"forecast sky images: {frames_fc.shape} uint8")

    if a.out:
        np.savez_compressed(a.out, key=a.key, ghi_forecast=ghi_fc, frames_forecast=frames_fc,
                            ghi_measured=w["I"][CTX:], frames_measured=w["frames"][CTX:], datetime=w["datetime"])
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
