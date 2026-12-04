"""Train PVMM. Resumable.

    python train.py --config configs/pvmm_sirta_c64.yaml --max-steps 100000
          [--run-dir DIR] [--resume CKPT] [--save-every K] [--log-every L]

Run from the repository root; relative paths in the config resolve against it.
New run: creates <Main_logging_path>/<folder>/<version>/{checkpoints,stats} and run_manifest.json
(config snapshot, code md5s, cache identity).
Resume: --resume <checkpoint> continues in that checkpoint's run dir: weights, EMA, optimizer,
step and every RNG state are restored (PVMM.Model.rng_state), so the loss sequence continues as if
uninterrupted (tests/test_resume.py). Checkpoints (every --save-every steps) are never overwritten.
Start each run in a fresh process: on a 12 GB card, a long-lived process that held other GPU work
spilled into shared memory and slowed down.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from models import PVMM  # noqa: E402
from models.PVMM_utils.pvmm_data import WindowStore  # noqa: E402

CODE = ["models/PVMM.py", "models/PVMM_utils/__init__.py", "models/PVMM_utils/pvmm_net.py",
        "models/PVMM_utils/pvmm_diffusion.py", "models/PVMM_utils/pvmm_data.py",
        "train.py", "models/PVMM_utils/VENDORED_FROM.txt"]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir")
    ap.add_argument("--resume")
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--save-every", type=int)
    ap.add_argument("--log-every", type=int)
    a = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = PVMM.load_config(a.config)
    t = cfg["Training"]
    save_every = a.save_every or t["save_every"]
    log_every = a.log_every or t["log_every"]

    if a.resume:
        run = os.path.dirname(os.path.dirname(os.path.abspath(a.resume)))
    else:
        run = os.path.abspath(a.run_dir) if a.run_dir else PVMM.new_run_dirs(cfg)["run"]
    ckpt_dir, stats_dir = os.path.join(run, "checkpoints"), os.path.join(run, "stats")

    store = WindowStore(cfg["Data"]["cache_dir"], in_ram=bool(cfg["Data"].get("cache_in_ram", False)))
    train_idx = store.indices(cfg["Data"]["train_split"])
    model = PVMM.Model(cfg, "cuda")
    if a.resume:
        model.load(a.resume)
        print(f"resumed {a.resume} at step {model.step}", flush=True)
    else:
        os.makedirs(ckpt_dir, exist_ok=False)
        os.makedirs(stats_dir, exist_ok=True)
        cache = cfg["Data"]["cache_dir"]
        man = dict(created=dt.datetime.now().isoformat(timespec="seconds"), run_dir=run, config=cfg,
                   num_params=model.num_param, train_windows=int(len(train_idx)),
                   code_md5={c: md5(os.path.join(ROOT, c)) for c in CODE},
                   cache={f: (os.path.getsize(os.path.join(cache, f)), md5(os.path.join(cache, f)) if f != "frames_uint8.npy" else "size only")
                          for f in ("frames_uint8.npy", "frames_meta.npz", "windows.npz")})
        with open(os.path.join(run, "run_manifest.json"), "x") as f:
            json.dump(man, f, indent=2, default=str)
    log = PVMM.TrainLog(stats_dir)
    # release the caching allocator every K steps so the process never spills into Windows shared GPU memory;
    # allocator-only, the computation is unchanged
    empty_every = int(t.get("empty_cache_every", 0) or 0)
    print(f"empty_cache_every = {empty_every or 'off'}", flush=True)
    t0, last = time.time(), model.step
    while model.step < a.max_steps:
        out = model.train_step(store, train_idx)
        if empty_every and model.step % empty_every == 0:
            torch.cuda.empty_cache()
        if model.step % log_every == 0:
            torch.cuda.synchronize()
            el = time.time() - t0
            log.write(dict(step=model.step, loss=f"{out['loss']:.6f}", loss_image=f"{out['loss_image']:.6f}",
                           loss_pv=f"{out['loss_pv']:.6f}", s_per_step=f"{el / (model.step - last):.3f}",
                           peak_mem_gb=f"{torch.cuda.max_memory_allocated() / 2**30:.2f}",
                           time=dt.datetime.now().isoformat(timespec="seconds")))
        if model.step % save_every == 0:
            p = model.save(ckpt_dir)
            print(f"step {model.step}: saved {p} ({(time.time() - t0) / (model.step - last):.2f} s/step)", flush=True)
    print(f"done at step {model.step}", flush=True)


if __name__ == "__main__":
    main()
