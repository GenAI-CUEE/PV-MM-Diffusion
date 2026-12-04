"""Sample PVMM forecasts for a fixed window subset, storing every raw sample. Extendable (S = 10 -> 30).

    python eval/sample.py --checkpoint CKPT --weights raw|ema --subset CSV --samples S --block B
          --out DIR [--cache-dir DIR] [--limit N] [--microbatch M] [--mode full|pv_only] [--score]

* Deployment mode SI PV -> SI PV: both histories are the real (clean) frames 0-7; DPM-Solver++
  single-step, network evaluations = the checkpoint config's PVMM.Sampler.steps (released config: 50),
  order 3, logSNR (pvmm_diffusion.SAMPLER). PV is decoded to GHI with the target-time Iclr:
  I = (x + 1) * max(Iclr, 50) (pvmm_data.pv_decode).
  --mode pv_only (PVMM "PV -> PV", paper Table 3): the image history is zeroed by the training code's
  own placeholder step (pvmm_diffusion.apply_placeholder, MODE_PV_ONLY) before the solver. Default --mode full.
* Sample (instance_id, sample_index) starts from its own seeded noise; batches hold `--block` samples of
  ONE window (sample indices kB..kB+B-1), so a later run with more samples adds new blocks only.
* Per window and block: DIR/samples/<instance_id>_s<first>-<last>.npz with pv_x (B,8), ghi (B,8),
  frames uint8 (B,8,64,64,3), sample_index (B,), plus gt, iclr, ghi_issue and the window key.
  Existing files are skipped, so an interrupted run resumes.
* DIR/sampling_manifest.json freezes checkpoint path + md5, weights, sampler settings, block size, subset
  md5 and code md5s. A rerun or extension REFUSES to start if any of these differ.
* --cache-dir: the frame store from dataloader/build_cache.py (default: the cache_dir stored in the
  checkpoint's config).
* --score: pooled fair CRPS (W/m2, windows x 8 horizons) of the stored samples and of smart persistence,
  per window to DIR/crps_per_window.csv and pooled to DIR/score.json.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from models import PVMM  # noqa: E402
from models.PVMM_utils import pvmm_diffusion as D  # noqa: E402
from models.PVMM_utils.pvmm_data import CTX, WindowStore, instance_id, pv_decode  # noqa: E402

CODE = ["models/PVMM.py", "models/PVMM_utils/pvmm_net.py", "models/PVMM_utils/pvmm_diffusion.py",
        "models/PVMM_utils/pvmm_data.py", "eval/sample.py"]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def frozen(a, cfg):
    d = dict(checkpoint=os.path.abspath(a.checkpoint), checkpoint_md5=md5(a.checkpoint), weights=a.weights,
             sampler=D.SAMPLER, sampler_cfg=cfg["PVMM"]["Sampler"], block=a.block, bf16=True,
             noise_seed_base=D.NOISE_SEED_BASE, subset=os.path.abspath(a.subset), subset_md5=md5(a.subset),
             code_md5={c: md5(os.path.join(ROOT, c)) for c in CODE}, mode=a.mode)
    # memory options: sampler settings are unchanged; microbatch changes the GPU batch of each network
    # evaluation, hence floating-point results, so it is part of the frozen layout (an extension must use
    # the same value). Recorded only when used.
    if a.microbatch:
        d["microbatch"] = a.microbatch
    if a.empty_cache_per_eval:
        d["empty_cache_per_eval"] = True
    return d


def memory_options(anet, a):
    import types
    f0 = anet.forward
    mb, ec = a.microbatch, a.empty_cache_per_eval

    def fwd(self, video, audio, t, **k):
        if mb and video.shape[0] > mb:
            parts = [f0(video[i:i + mb], audio[i:i + mb], t[i:i + mb], **k) for i in range(0, video.shape[0], mb)]
            out = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        else:
            out = f0(video, audio, t, **k)
        if ec:
            torch.cuda.empty_cache()
        return out
    if mb or ec:
        anet.forward = types.MethodType(fwd, anet)
    return anet


def sample(a):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    man_path = os.path.join(a.out, "sampling_manifest.json")
    want = frozen(a, cfg)
    if os.path.exists(man_path):
        have = json.load(open(man_path))
        diff = [k for k in want if json.dumps(want[k], sort_keys=True) != json.dumps(have.get(k), sort_keys=True)]
        if diff:
            sys.exit(f"REFUSED: {man_path} was written with different {diff}; extension must use the same "
                     "checkpoint, weights, sampler, block layout, subset and code")
    else:
        os.makedirs(os.path.join(a.out, "samples"), exist_ok=True)
        with open(man_path, "x") as f:
            json.dump(dict(want, step=ck["step"]), f, indent=2)
    model = PVMM.Model(cfg, "cuda")
    model.net.load_state_dict(ck["net"])
    model.ema.load_state_dict(ck["ema"])
    del ck
    net = (model.ema if a.weights == "ema" else model.net).eval()
    anet = memory_options(D.AutocastNet(net, bf16=True), a)
    store = WindowStore(a.cache_dir or cfg["Data"]["cache_dir"])
    keys = pd.read_csv(a.subset)["key_first_future"].tolist()[: a.limit]
    absent = [k for k in keys if k not in store.pos]
    if absent:      # e.g. a dataset built from SIRTA's re-issued 2023 files lacks 73 of the 1,754 clean windows
        print(f"WARNING: {len(absent)} of {len(keys)} subset windows are not in this frame store and are skipped "
              "(README.md, 'Data')", flush=True)
        keys = [k for k in keys if k in store.pos]
    assert a.samples % a.block == 0
    times = []
    for n, key in enumerate(keys):
        w = store.pos[key]
        iid = instance_id(key)
        for b0 in range(0, a.samples, a.block):
            path = os.path.join(a.out, "samples", f"{iid}_s{b0:03d}-{b0 + a.block - 1:03d}.npz")
            if os.path.exists(path):
                continue
            t0 = time.time()
            video, pv, raw = store.batch([w] * a.block, "cuda")
            if a.mode == "pv_only":
                video, pv = D.apply_placeholder(video, pv, torch.full((a.block,), D.MODE_PV_ONLY, device=video.device))
            solver = D.ContextDPMSolver(anet, model.diffusion, video, pv)
            x = solver.sample_singlestep(D.initial_noise([iid] * a.block, list(range(b0, b0 + a.block)), "cuda"),
                                         steps=cfg["PVMM"]["Sampler"]["steps"], order=cfg["PVMM"]["Sampler"]["order"],
                                         skip_type=cfg["PVMM"]["Sampler"]["skip_type"])
            pv_x = x["audio"][:, 0, CTX:].float().cpu().numpy()
            fr = ((x["video"][:, CTX:].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 1, 3, 4, 2).cpu().numpy()
            r = raw[0]
            np.savez_compressed(path, key=key, instance_id=iid, sample_index=np.arange(b0, b0 + a.block),
                                pv_x=pv_x.astype(np.float32), ghi=pv_decode(pv_x, r["Iclr"][CTX:]).astype(np.float32),
                                frames=fr, gt=r["I"][CTX:], iclr=r["Iclr"][CTX:], ghi_issue=r["I"][CTX - 1],
                                iclr_issue=r["Iclr"][CTX - 1], nfe=solver.nfe)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        if times and (n + 1) % 10 == 0:
            print(f"{n + 1}/{len(keys)} windows, {np.mean(times):.1f} s per block of {a.block}", flush=True)
    if times:
        with open(os.path.join(a.out, "timing.json"), "a") as f:
            f.write(json.dumps(dict(blocks=len(times), block=a.block, mean_s_per_block=float(np.mean(times)),
                                    s_per_window_at_S=float(np.mean(times)) * a.samples / a.block, S=a.samples)) + "\n")


def load_samples(out, keys, S):
    rows = []
    for key in keys:
        files = sorted(glob.glob(os.path.join(out, "samples", f"{instance_id(key)}_s*.npz")))
        parts = [np.load(f) for f in files]
        si = np.concatenate([p["sample_index"] for p in parts])
        ghi = np.concatenate([p["ghi"] for p in parts])[np.argsort(si)][:S]
        p0 = parts[0]
        rows.append(dict(key=key, ghi=ghi, gt=p0["gt"], iclr=p0["iclr"], ghi_issue=float(p0["ghi_issue"]),
                         iclr_issue=float(p0["iclr_issue"]), n=len(si)))
    return rows


def score(a):
    from metrics import crps_samples
    keys = pd.read_csv(a.subset)["key_first_future"].tolist()[: a.limit]
    have = [k for k in keys if glob.glob(os.path.join(a.out, "samples", f"{instance_id(k)}_s*.npz"))]
    if len(have) < len(keys):
        print(f"WARNING: scoring {len(have)} of {len(keys)} subset windows; the others have no samples "
              "(not in the frame store, or not sampled yet)", flush=True)
    keys = have
    rows = load_samples(a.out, keys, a.samples)
    assert all(r["n"] >= a.samples for r in rows), "missing samples"
    y = np.stack([r["gt"] for r in rows])
    s = np.stack([r["ghi"] for r in rows])                                  # N, S, 8
    k0 = np.array([r["ghi_issue"] / max(r["iclr_issue"], 1.0) for r in rows])
    spm = k0[:, None] * np.clip(np.stack([r["iclr"] for r in rows]), 1.0, None)   # smart persistence
    c = crps_samples(y, s, "fair")
    c_spm = np.abs(spm - y)
    pd.DataFrame(dict(key=keys, crps=c.mean(1), crps_spm=c_spm.mean(1))).to_csv(os.path.join(a.out, "crps_per_window.csv"), index=False)
    res = dict(windows=len(rows), S=a.samples, crps=float(c.mean()), crps_spm=float(c_spm.mean()),
               crpss=float(1 - c.mean() / c_spm.mean()), finite=bool(np.isfinite(s).all()),
               ghi_sample_range=[float(s.min()), float(s.max())])
    json.dump(res, open(os.path.join(a.out, "score.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--weights", choices=["raw", "ema"], required=True)
    ap.add_argument("--subset", required=True, help="CSV with a key_first_future column, e.g. splits/sirta_2023/test_clean_1754.csv")
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-dir", help="frame store from dataloader/build_cache.py (default: the checkpoint config's Data.cache_dir)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--no-sample", action="store_true")
    ap.add_argument("--microbatch", type=int, default=0, help="split each network evaluation into GPU batches of this size")
    ap.add_argument("--empty-cache-per-eval", action="store_true", help="torch.cuda.empty_cache() after each network evaluation")
    ap.add_argument("--mode", choices=["full", "pv_only"], default="full",
                    help="full = SI PV -> SI PV (default); pv_only = PV -> PV, image history zeroed as in training")
    a = ap.parse_args()
    if not a.no_sample:
        sample(a)
    if a.score:
        score(a)


if __name__ == "__main__":
    main()
