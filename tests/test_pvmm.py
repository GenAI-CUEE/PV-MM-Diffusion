"""PVMM implementation tests. All must pass before any real training.

    python tests/test_pvmm.py [--overfit | --overfit-only]      (from the repository root; needs a CUDA GPU
                                                                 and the frame store, dataloader/build_cache.py)

1 shapes (both modalities; PV length 16 and 16 video frames at every block)
2 history bit-identical after forward noising, every DDPM step, every DPM-Solver++ step
3 loss mask: perturbing predictions on history leaves the loss unchanged (all three modes)
4 placeholder: mode frequencies over 30k draws, exact zeros, image loss dropped in PV-only
5 DPM-Solver++ single-step (60 NFE) and DDPM (1,000 steps) recover a toy Gaussian's mean/std
6 overfit one batch of 4 real windows: loss falls > 90 % (only with --overfit; ~1 h on the 3060)
7 seeds: same (instance_id, sample_index) -> bit-identical sample; different index -> different
8 extra: gradient checkpointing replays the same window shift and dropout (grads equal with/without)
Writes outputs/pvmm/tests/step3_tests.txt (and step3_overfit.csv with --overfit).
The frame store is read from outputs/pvmm/cache, or from the folder in the PVMM_CACHE environment variable.
"""
import os
import random
import sys
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore", category=SyntaxWarning)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "outputs", "pvmm", "tests")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from models.PVMM_utils import mm_unet, pvmm_diffusion as D  # noqa: E402
from models.PVMM_utils.pvmm_data import WindowStore, instance_id  # noqa: E402
from models.PVMM_utils.pvmm_net import CTX, SHIFT_RNG, build_net  # noqa: E402

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEV = "cuda"
CACHE = os.environ.get("PVMM_CACHE", os.path.join(ROOT, "outputs", "pvmm", "cache"))
LOG, OK = [], []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    line = ("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else "")
    LOG.append(line)
    print(line, flush=True)


def hist_equal(x, cv, cp):
    return torch.equal(x["video"][:, :CTX], cv[:, :CTX]) and torch.equal(x["audio"][:, :, :CTX], cp[:, :, :CTX])


class ToyGaussian(torch.nn.Module):
    """Exact eps-predictor for data whose future elements are iid N(m, s^2) per modality:
    E[eps | x_t] = sigma (x_t - a m) / (a^2 s^2 + sigma^2), a = sqrt(abar_t), sigma = sqrt(1 - abar_t)."""
    video_out_channels, audio_out_channels = 3, 1

    def __init__(self, diffusion, mv, sv, mp, sp):
        super().__init__()
        self.abar = torch.tensor(diffusion.alphas_cumprod, dtype=torch.float64)
        self.mv, self.sv, self.mp, self.sp = mv, sv, mp, sp

    def eps(self, x, t, m, s):
        ab = self.abar.to(x.device)[t.long()].view(-1, *([1] * (x.dim() - 1)))
        a, sig = ab.sqrt(), (1 - ab).sqrt()
        return (sig * (x.double() - a * m) / (a ** 2 * s ** 2 + sig ** 2)).float()

    def forward(self, video, audio, t, **kw):
        return self.eps(video, t, self.mv, self.sv), self.eps(audio, t, self.mp, self.sp)


def toy_context(b, hv, wv):
    cv = torch.zeros(b, 16, 3, hv, wv, device=DEV)
    cp = torch.zeros(b, 1, 16, device=DEV)
    cv[:, :CTX] = 0.5
    cp[:, :, :CTX] = 0.7
    return cv, cp


def real_windows(n, seed=0):
    ws = WindowStore(CACHE)
    idx = np.random.default_rng(seed).choice(ws.indices("train"), n, replace=False)
    return ws, idx


def main(overfit):
    diff = D.make_diffusion()
    g = torch.Generator().manual_seed(0)

    # ---------------------------------------------------------------- 1 shapes
    net = build_net().to(DEV).eval()
    ws, idx = real_windows(2)
    video, pv, _ = ws.batch(idx, DEV)
    seen = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: seen.append((tuple(out[0].shape), tuple(out[1].shape))))
             for m in net.modules() if isinstance(m, mm_unet.ResBlock)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ev, ep = net(video, pv, torch.tensor([10, 900], device=DEV))
    for h in hooks:
        h.remove()
    pv_lens = sorted({s[1][2] for s in seen})
    frames = sorted({s[0][1] for s in seen})
    spatial = sorted({s[0][3] for s in seen})
    check("1 shapes: outputs match inputs for both modalities",
          tuple(ev.shape) == tuple(video.shape) == (2, 16, 3, 64, 64) and tuple(ep.shape) == tuple(pv.shape) == (2, 1, 16),
          f"video {tuple(ev.shape)}, PV {tuple(ep.shape)}")
    check("1 shapes: no temporal downsampling (PV length and frame count 16 at every ResBlock)",
          pv_lens == [16] and frames == [16], f"{len(seen)} ResBlocks, PV lengths {pv_lens}, frames {frames}, "
                                                f"spatial sizes {spatial}")

    # -------------------------------------------------------- 2 context bit-identity
    t = torch.randint(0, 1000, (2,), generator=g).to(DEV)
    nv, np_ = torch.randn_like(video), torch.randn_like(pv)
    vt, pt = D.noised_inputs(diff, video, pv, t, nv, np_)
    check("2 history bit-identical after forward noising, future changed",
          torch.equal(vt[:, :CTX], video[:, :CTX]) and torch.equal(pt[:, :, :CTX], pv[:, :, :CTX])
          and not torch.equal(vt[:, CTX:], video[:, CTX:]))
    toy = ToyGaussian(diff, -0.2, 0.3, 0.3, 0.2)
    cv, cp = toy_context(4, 4, 4)
    steps_ok = []
    xT = {"video": torch.randn(4, 16, 3, 4, 4, device=DEV), "audio": torch.randn(4, 1, 16, device=DEV)}
    D.ddpm_sample(toy, diff, cv, cp, xT, step_hook=lambda x: steps_ok.append(hist_equal(x, cv, cp)))
    check("2 history bit-identical after every DDPM step", all(steps_ok) and len(steps_ok) == 1000,
          f"{sum(steps_ok)}/{len(steps_ok)} steps")
    steps_ok = []
    cvr, cpr = D.apply_placeholder(video, pv, torch.tensor([0, 2], device=DEV))
    solver = D.ContextDPMSolver(D.AutocastNet(net), diff, cvr, cpr)
    x0 = solver.sample_singlestep(D.initial_noise([1, 2], [0, 0], DEV),
                                  step_hook=lambda x: steps_ok.append(hist_equal(x, cvr, cpr)))
    check("2 history bit-identical after every DPM-Solver++ step (real net, both and PV-only modes)",
          all(steps_ok) and hist_equal(x0, cvr, cpr) and solver.nfe == 60,
          f"{sum(steps_ok)}/{len(steps_ok)} updates, {solver.nfe} network evaluations")

    # ------------------------------------------------------------------ 3 loss mask
    b = 3
    v0, p0 = torch.randn(b, 16, 3, 64, 64, device=DEV), torch.randn(b, 1, 16, device=DEV)
    fixed_v, fixed_p = torch.randn_like(v0), torch.randn_like(p0)
    fake = lambda vt_, pt_, t_: (fixed_v, fixed_p)                       # noqa: E731
    modes = torch.tensor([0, 1, 2], device=DEV)
    tt = torch.tensor([5, 500, 995], device=DEV)
    nv, np_ = torch.randn_like(v0), torch.randn_like(p0)
    base = D.training_loss(fake, diff, v0, p0, tt, modes, nv, np_)

    def perturb(ev_, ep_):
        ev_, ep_ = ev_.clone(), ep_.clone()
        ev_[:, :CTX] += 100.0
        ep_[:, :, :CTX] -= 100.0
        return ev_, ep_
    pert = D.training_loss(fake, diff, v0, p0, tt, modes, nv, np_, pred_hook=perturb)

    def perturb_future(ev_, ep_):
        ev_, ep_ = ev_.clone(), ep_.clone()
        ev_[:, CTX:] += 1.0
        ep_[:, :, CTX:] += 1.0
        return ev_, ep_
    fut = D.training_loss(fake, diff, v0, p0, tt, modes, nv, np_, pred_hook=perturb_future)
    check("3 loss unchanged when history predictions are perturbed (modes both / image-only / PV-only)",
          all(torch.equal(base[k], pert[k]) for k in base), "per-sample loss " + str([round(float(x), 4) for x in base["loss"]]))
    check("3 control: perturbing future predictions does change the loss",
          not torch.equal(base["loss"], fut["loss"]))

    # ---------------------------------------------------------------- 4 placeholder
    m = D.draw_modes(30000, torch.Generator().manual_seed(1))
    freq = torch.bincount(m, minlength=3).float() / m.numel()
    check("4 mode frequencies over 30k draws within 1/3 +- 0.01", bool((freq - 1 / 3).abs().max() < 0.01),
          "both / image-only / PV-only = " + " / ".join(f"{f:.4f}" for f in freq.tolist()))
    vz, pz = D.apply_placeholder(v0, p0, modes)
    zero_ok = (torch.equal(vz[0], v0[0]) and torch.equal(pz[0], p0[0])                      # both: untouched
               and torch.equal(vz[1], v0[1]) and bool((pz[1, :, :CTX] == 0).all()) and torch.equal(pz[1, :, CTX:], p0[1, :, CTX:])
               and bool((vz[2, :CTX] == 0).all()) and torch.equal(vz[2, CTX:], v0[2, CTX:]) and torch.equal(pz[2], p0[2]))
    check("4 zeros exactly in the dropped history, nothing else touched", zero_ok)
    check("4 image loss term is 0 in PV-only mode and > 0 otherwise",
          float(base["loss_image"][2]) == 0.0 and float(base["loss_image"][0]) > 0 and float(base["loss_image"][1]) > 0)

    # ------------------------------------------------------------- 5 toy Gaussian
    n = 2000
    cv, cp = toy_context(n, 4, 4)
    torch.manual_seed(5)
    xT = {"video": torch.randn(n, 16, 3, 4, 4, device=DEV), "audio": torch.randn(n, 1, 16, device=DEV)}
    res = {}
    res["DPM-Solver++ singlestep 60 NFE"] = D.ContextDPMSolver(toy, diff, cv, cp).sample_singlestep(xT)
    res["DDPM 1,000 steps"] = D.ddpm_sample(toy, diff, cv, cp, xT)
    for name, x in res.items():
        a = x["audio"][:, :, CTX:].double()
        v = x["video"][:, CTX:].double()
        err = [abs(float(a.mean()) - 0.3), abs(float(a.std()) / 0.2 - 1), abs(float(v.mean()) + 0.2), abs(float(v.std()) / 0.3 - 1)]
        check(f"5 {name} recovers N(0.3, 0.2^2) on PV and N(-0.2, 0.3^2) on video",
              err[0] < 0.01 and err[1] < 0.05 and err[2] < 0.01 and err[3] < 0.05,
              f"PV mean {float(a.mean()):.4f} std {float(a.std()):.4f}; video mean {float(v.mean()):.4f} std {float(v.std()):.4f}")

    # --------------------------------------------------------------------- 7 seeds
    ws, idx = real_windows(1, seed=7)
    video, pv, raw = ws.batch(np.repeat(idx, 10), DEV)
    iid = instance_id(raw[0]["key"])

    def block(si0):
        s = D.ContextDPMSolver(D.AutocastNet(net), diff, video, pv)
        return s.sample_singlestep(D.initial_noise([iid] * 10, list(range(si0, si0 + 10)), DEV))
    a1, a2 = block(0), block(0)
    n1, n2 = D.initial_noise([iid], [3], "cpu"), D.initial_noise([iid], [3], "cpu")
    check("7 same (instance_id, sample_index) reproduces the initial noise and the full sample bit for bit",
          torch.equal(n1["video"], n2["video"]) and torch.equal(a1["video"], a2["video"]) and torch.equal(a1["audio"], a2["audio"]),
          f"instance_id {iid}, block of 10, 60 NFE twice")
    diffs = [not torch.equal(a1["audio"][i, :, CTX:], a1["audio"][j, :, CTX:]) for i in range(10) for j in range(i + 1, 10)]
    check("7 different sample_index values give different samples", all(diffs), f"{sum(diffs)}/{len(diffs)} pairs differ")
    del net
    torch.cuda.empty_cache()

    # --------------------------------------------- 8 checkpoint replays shift + dropout
    ckpt_fn = mm_unet.checkpoint

    def grads(use_ckpt, rng_impl):
        # CrossAttentionBlock checkpoints unconditionally (multimodal_unet.py:652), so "without" must
        # replace the checkpoint helper itself, not just pass use_checkpoint=False.
        mm_unet.random = rng_impl
        mm_unet.checkpoint = ckpt_fn if use_ckpt else (lambda func, inputs, params, flag: func(*inputs))
        small = build_net(model_channels=32, num_head_channels=32, use_checkpoint=use_ckpt).to(DEV).train()
        torch.manual_seed(11)
        small.load_state_dict(torch.load(os.path.join(OUT, "_t8_init.pt"), weights_only=True))
        torch.manual_seed(12)
        torch.cuda.manual_seed(12)
        if isinstance(rng_impl, random.Random):
            rng_impl.seed(12)
        out = D.training_loss(small, diff, v8, p8, t8, m8, n8v, n8p)
        out["loss"].sum().backward()
        mm_unet.random = SHIFT_RNG
        mm_unet.checkpoint = ckpt_fn
        return torch.cat([p.grad.flatten() for p in small.parameters() if p.grad is not None])
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(10)
    init_net = build_net(model_channels=32, num_head_channels=32)
    with torch.no_grad():               # MM-Diffusion zero-initialises every output projection (zero_module), so at
        for q in init_net.parameters():  # init all gradients above the last layer are 0 and no test can see the shift
            q.add_(0.02 * torch.randn_like(q))
    torch.save(init_net.state_dict(), os.path.join(OUT, "_t8_init.pt"))
    v8, p8 = torch.randn(2, 16, 3, 64, 64, device=DEV).clamp(-1, 1), torch.randn(2, 1, 16, device=DEV).clamp(-1, 1)
    t8, m8 = torch.tensor([100, 700], device=DEV), torch.tensor([0, 0], device=DEV)
    n8v, n8p = torch.randn_like(v8), torch.randn_like(p8)
    g_plain, g_ckpt = grads(False, SHIFT_RNG), grads(True, SHIFT_RNG)
    rel = float((g_plain - g_ckpt).norm() / g_plain.norm())
    gp_plain, gp_ckpt = grads(False, random.Random()), grads(True, random.Random())
    rel_py = float((gp_plain - gp_ckpt).norm() / gp_plain.norm())
    os.remove(os.path.join(OUT, "_t8_init.pt"))
    check("8 checkpointing replays window shift and dropout: grads with == without checkpointing",
          rel < 1e-5 and rel_py > 1e-3, f"relative grad difference {rel:.2e} with torch-RNG shifts; {rel_py:.2e} with the vendored "
                      f"Python random (the upstream inconsistency)")

    if overfit:
        overfit_test()


def overfit_test():
    """6: one fixed batch of 4 real train windows, mode 'both', training conditions (random t and noise,
    dropout on, bf16, AdamW lr 1e-4). Progress metric: loss on a FIXED set of 16 (t, noise) draws per
    window (net in eval mode), so the curve is deterministic. Pass: <= 10 % of the step-0 value."""
    import csv
    diff = D.make_diffusion()
    net = build_net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.0)
    ws, idx = real_windows(4, seed=6)
    video, pv, raw = ws.batch(idx, DEV)
    modes = torch.zeros(4, dtype=torch.long, device=DEV)
    g = torch.Generator().manual_seed(66)
    ev_t = [torch.full((4,), int(t), device=DEV) for t in np.linspace(0, 999, 16).round()]
    ev_n = [(torch.randn(video.shape, generator=g).to(DEV), torch.randn(pv.shape, generator=g).to(DEV)) for _ in ev_t]

    def eval_loss():
        net.eval()
        tot = 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t, (nv, np_) in zip(ev_t, ev_n):
                tot += float(D.training_loss(net, diff, video, pv, t, modes, nv, np_)["loss"].mean())
        net.train()
        return tot / len(ev_t)
    rows, l0 = [], eval_loss()
    rows.append(dict(step=0, eval_loss=l0, train_loss="", seconds=0.0))
    print(f"   overfit step 0: eval loss {l0:.4f}", flush=True)
    t0, passed_at, step = time.time(), None, 0
    for step in range(1, 1501):
        t = torch.randint(0, 1000, (4,), generator=g).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = D.training_loss(net, diff, video, pv, t, modes)
        opt.zero_grad(set_to_none=True)
        out["loss"].mean().backward()
        opt.step()
        if step % 10 == 0 and step <= 50:
            torch.cuda.synchronize()
            print(f"   overfit step {step}: {(time.time() - t0) / step:.2f} s/step, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB allocated, "
                  f"{torch.cuda.memory_reserved() / 2**30:.2f} GB reserved", flush=True)
        if step % 50 == 0:
            le = eval_loss()
            rows.append(dict(step=step, eval_loss=le, train_loss=float(out["loss"].mean()), seconds=time.time() - t0))
            print(f"   overfit step {step}: eval loss {le:.4f} ({le / l0:.1%} of start), {time.time() - t0:.0f} s", flush=True)
            if le <= 0.1 * l0:
                passed_at = step
                break
    with open(os.path.join(OUT, "step3_overfit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    check("6 overfit: loss on one batch of 4 real windows falls > 90 %", passed_at is not None,
          f"step-0 eval loss {l0:.4f} -> {rows[-1]['eval_loss']:.4f} at step {rows[-1]['step']}"
          f" ({rows[-1]['eval_loss'] / l0:.1%}), {rows[-1]['seconds'] / max(rows[-1]['step'], 1):.2f} s/step incl. eval; "
          f"windows {[r['key'] for r in raw]}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()
    if "--overfit-only" in sys.argv:        # test 6 alone, in a fresh process (no memory held by tests 1-8)
        overfit_test()
    else:
        main("--overfit" in sys.argv)
    LOG.append(f"{sum(OK)}/{len(OK)} checks passed ({time.time() - t_start:.0f} s)")
    name = ("step3_test6_overfit.txt" if "--overfit-only" in sys.argv
            else "step3_tests_overfit.txt" if "--overfit" in sys.argv else "step3_tests.txt")
    open(os.path.join(OUT, name), "w").write("\n".join(LOG) + "\n")
    print(LOG[-1])
    sys.exit(0 if all(OK) else 1)
