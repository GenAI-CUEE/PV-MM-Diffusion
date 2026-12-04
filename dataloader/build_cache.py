"""Frame store + window index for PVMM. No model, no training. Run once after preprocessing/.

    python dataloader/build_cache.py [--data-folder sirta_2023_image64-localtime_ICHP-daytime-dhi]
          [--splits-dir splits/sirta_2023] [--test-subset splits/sirta_2023/test_clean_1754.csv]
          [--out outputs/pvmm/cache]

Reads the dataset folder built by preprocessing/ (see preprocessing/README.md):
sirta_data_2023.csv [Datetime, I, Iclr] inner-merged with sirta_image_2023.pickle
[LocalDatetime -> Datetime, h5img], duplicates dropped. Writes to --out:

  frames_uint8.npy   (F, 64, 64, 3) uint8, each frame once, sorted by time (memmap-able, ~1.6 GB)
  frames_meta.npz    datetime (F,) str 'YYYY-mm-dd HH:MM:SS', I (F,), Iclr (F,)  [W/m2]
  windows.npz        start (W,) int64: window = frames start..start+15 (8 history + 8 future)
                     key (W,) str = first future frame (start+8), the key the split lists use
                     in_train / in_valid / in_test / in_clean (W,) bool
  cache_report.txt   counts and the checks below

Only REGULAR windows are indexed: all 16 frames exactly 2 min apart (no skipped frame, no night).
in_clean marks test windows on days that appear in neither the training nor the validation list
(the shipped lists share 11 days between train and test; PORTING_NOTES.md, "Data").
Checks: no train window shares a day with a clean window (FAIL otherwise). Windows of --test-subset that are
not indexed are reported as WARN: a dataset built from SIRTA's files as re-issued in February 2025 lacks 73 of
the 1,754 clean test windows (README.md, "Data"). An indexed window always has its 16 consecutive frames, so a
dropped minute removes a window rather than shifting it.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
CTX, FUT = 8, 8
LIST = "%s_Tr0p80-Val0p10-Test0p10-Frame-2x8-to-2x8.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default=os.path.join(ROOT, "sirta_2023_image64-localtime_ICHP-daytime-dhi"))
    ap.add_argument("--splits-dir", default=os.path.join(ROOT, "splits", "sirta_2023"))
    ap.add_argument("--test-subset", default=os.path.join(ROOT, "splits", "sirta_2023", "test_clean_1754.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "pvmm", "cache"))
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    rep = []
    csv = pd.read_csv(os.path.join(a.data_folder, "sirta_data_2023.csv"), usecols=["Datetime", "I", "Iclr"], index_col=False)
    csv["Datetime"] = pd.to_datetime(csv["Datetime"])
    csv = csv.drop_duplicates(subset="Datetime")
    pk = pd.read_pickle(os.path.join(a.data_folder, "sirta_image_2023.pickle"))
    pk["Datetime"] = pd.to_datetime(pk["LocalDatetime"])
    pk = pk.drop(columns=["LocalDatetime"]).drop_duplicates(subset="Datetime")[["Datetime", "h5img"]]
    df = pd.merge(csv, pk, on="Datetime", how="inner").drop_duplicates(subset="Datetime")
    df = df.sort_values("Datetime").reset_index(drop=True)
    shapes = {np.asarray(x).shape for x in df["h5img"].iloc[:2000]}
    dtypes = {np.asarray(x).dtype for x in df["h5img"].iloc[:2000]}
    assert shapes == {(64, 64, 3)} and dtypes == {np.dtype("uint8")}, (shapes, dtypes)
    F = len(df)
    rep.append(f"csv rows {len(csv)}, pickle rows {len(pk)}, merged frames {F}")

    frames = np.lib.format.open_memmap(os.path.join(out, "frames_uint8.npy"), mode="w+",
                                       dtype=np.uint8, shape=(F, 64, 64, 3))
    for i, x in enumerate(df["h5img"].to_numpy()):
        frames[i] = x
    frames.flush()
    del frames
    dt_str = df["Datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy().astype("U19")   # not object: loadable without pickle
    np.savez(os.path.join(out, "frames_meta.npz"), datetime=dt_str,
             I=df["I"].to_numpy(np.float64), Iclr=df["Iclr"].to_numpy(np.float64))

    t = df["Datetime"].to_numpy()
    ok_step = np.diff(t) == np.timedelta64(2, "m")                       # (F-1,)
    run = np.convolve(ok_step.astype(int), np.ones(CTX + FUT - 1, int), "valid") == CTX + FUT - 1
    start = np.flatnonzero(run).astype(np.int64)                          # 15 consecutive 2-min steps
    key = dt_str[start + CTX]
    lists = {n.lower(): set(l.strip() for l in open(os.path.join(a.splits_dir, LIST % n)) if l.strip())
             for n in ("Train", "Valid", "Test")}
    seen_days = {k[:10] for k in lists["train"] | lists["valid"]}
    clean = {k for k in lists["test"] if k[:10] not in seen_days}
    flags = {f"in_{n}": np.array([k in s for k in key]) for n, s in lists.items()}
    flags["in_clean"] = np.array([k in clean for k in key])
    np.savez(os.path.join(out, "windows.npz"), start=start, key=key, **flags)
    rep.append(f"regular windows {start.size}")
    for n, s in lists.items():
        rep.append(f"  {n} list: {len(s)} keys, {int(flags['in_' + n].sum())} regular windows indexed, "
                   f"{len(s) - int(flags['in_' + n].sum())} dropped (irregular, or a frame missing from csv/pickle)")
    rep.append(f"  clean test (test days in neither train nor valid): {len(clean)} keys, "
               f"{int(flags['in_clean'].sum())} regular windows indexed")

    # ---- checks
    ok = True
    pos = set(key)
    sub = pd.read_csv(a.test_subset)["key_first_future"].tolist()
    missing = [k for k in sub if k not in pos]
    rep.append(f"{'PASS' if not missing else 'WARN'}  windows of {os.path.basename(a.test_subset)} indexed: "
               f"{len(sub) - len(missing)}/{len(sub)}" + (f" (missing ones listed in missing_test_windows.txt)" if missing else ""))
    if missing:
        open(os.path.join(out, "missing_test_windows.txt"), "w").write("\n".join(missing) + "\n")
    tr_days = {k[:10] for k in key[flags["in_train"]]}
    cl_days = {k[:10] for k in key[flags["in_clean"]]}
    ok &= not (tr_days & cl_days)
    rep.append(f"{'PASS' if not (tr_days & cl_days) else 'FAIL'}  no train window on a clean day "
               f"({len(tr_days)} train days, {len(cl_days)} clean days, {len(tr_days & cl_days)} shared)")
    overlap = int((flags["in_train"] & flags["in_test"]).sum())
    rep.append(f"INFO  windows in both train and test lists: {overlap}")
    text = "\n".join(rep) + "\n"
    open(os.path.join(out, "cache_report.txt"), "w").write(text)
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
