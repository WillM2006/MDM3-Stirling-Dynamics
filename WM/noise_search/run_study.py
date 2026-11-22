"""Paired sensitivity experiment. Run with the project simulation environment.

Read-only inputs are the original Drive records and main at 853d548.
Set --data to the extracted sensor_data_states directory.
Prepares observed Welch spectra and the project's evaluator-only reference separately.
"""

import argparse
import contextlib
import hashlib
import io
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--wm", type=Path, default=HERE.parent)
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--stage", choices=["prepare", "fast", "mem"], default="prepare")
parser.add_argument("--jobs", type=int, default=4)
parser.add_argument("--out", type=Path, default=Path.cwd() / "noise_results")
args = parser.parse_args()
OUT = args.out.resolve()
OUT.mkdir(exist_ok=True, parents=True)
CACHE = OUT / "cache"
CACHE.mkdir(exist_ok=True, parents=True)
sys.path[:0] = [str(args.wm.resolve() / "results"), str(args.wm.resolve())]
import compare_methods as cm
import invert_waves as base
import sensors

SEEDS = [0, 5, 10, 15]
CONDS = [("nominal", 1)] + [
    (k, m) for k in ["white", "drift", "clock"] for m in [10, 100]
]


def cond_name(k, m):
    return f"{k}_{m}"


def relative(a, b):
    return 100 * (a / b - 1)


def group_id(path):
    return path.parent.name.removeprefix("seastate_"), int(path.name.split("_")[-1])


def stamp(path):
    state, seed = group_id(path)
    return f"{state}--{seed:02}"


def draw_streams(raw, state, seed):
    """Each record gets independent new errors; severity reuses the exact draw."""
    white = {}
    drift = {}
    clock = {}
    code = int.from_bytes(hashlib.sha256(state.encode()).digest()[:4], "little")
    for j, ch in enumerate(base.CHANNELS):
        fn, _ = base.SOURCES[ch]
        t = raw[fn]["t_s"]
        n = len(t)
        fs = round(1 / np.median(np.diff(t)))
        cfg = (
            sensors.PRES_ERR
            if j >= 3
            else sensors.ATT_ERR if j < 2 else sensors.ACC_ERR
        )
        gw, gd, gt = [
            np.random.default_rng(s)
            for s in np.random.SeedSequence([492731, code, seed, j]).spawn(3)
        ]
        white[ch] = gw.normal(size=n) * cfg["density"] * np.sqrt(fs / 2)
        if ch == "vert_acc":
            drift[ch] = np.cumsum(gd.normal(size=n)) * cfg["bias_rw"] / np.sqrt(fs)
        else:
            phi = np.exp(-1 / (cfg["tau"] * fs))
            x0 = cfg["drift"] * gd.normal()
            innovations = cfg["drift"] * np.sqrt(1 - phi**2) * gd.normal(size=n - 1)
            drift[ch] = np.r_[
                x0, lfilter([1.0], [1.0, -phi], innovations, zi=[phi * x0])[0]
            ]
        clock[ch] = gt.normal() * sensors.TIMING_JITTER
    return white, drift, clock


def modified(raw, kind, m, draws):
    if kind == "nominal":
        return raw
    # The archived recordings already contain nominal noise. Independent added variance is m²−1.
    amp = np.sqrt(m * m - 1)
    streams = {k: v.copy() for k, v in raw.items()}
    for ch in base.CHANNELS:
        fn, col = base.SOURCES[ch]
        y = raw[fn][col]
        if kind == "clock":
            t = raw[fn]["t_s"]
            # A fixed acquisition offset for each channel. Hold endpoints only beyond record support.
            q = np.clip(t + amp * draws[2][ch], t[0], t[-1])
            streams[fn][col] = CubicSpline(t, y)(q)
        else:
            streams[fn][col] = y + amp * draws[0 if kind == "white" else 1][ch]
    return streams


def load_streams(path):
    return {
        fn: pd.read_csv(path / (fn + ".csv"), float_precision="round_trip").to_records(
            index=False
        )
        for fn in ["pressure", "attitude", "accel"]
    }


def prep(path):
    dest = CACHE / (stamp(path) + ".npz")
    if dest.exists():
        return
    state, seed = group_id(path)
    raw = load_streams(path)
    draws = draw_streams(raw, state, seed)
    spec = {}
    for k, m in CONDS:
        streams = modified(raw, k, m, draws)
        # Route native-rate sensor arrays through the original I/O and DSP functions.
        with patch.object(
            np, "genfromtxt", side_effect=lambda p, **kw: streams[Path(p).stem]
        ):
            tc, X = base.read_channels(path, base.CHANNELS)
        f, S = base.welch_matrix(X)
        sel = (f >= base.BAND[0]) & (f <= base.BAND[1])
        spec[cond_name(k, m)] = S[sel]
        if k == "nominal" and state == "A_wind" and seed == 0:
            td, Xd = base.read_channels(path, base.CHANNELS)
            np.testing.assert_array_equal(tc, td)
            np.testing.assert_allclose(X, Xd, atol=1e-12, rtol=1e-12)
    op = np.load(CACHE / "operators.npz")
    p = base.read_params(path)
    assert (
        p["depth"] == 15
        and p["n_bem"] == 100
        and p["n_dir"] == 72
        and p["n_freq"] == 6400
        and p["seed"] == seed
    )
    origpos = base.sensor_positions(str(path / "sensor_info.csv"))[0]
    np.testing.assert_array_equal(
        op["positions"],
        [origpos[c] for c in base.CHANNELS if c.startswith("P")] + [origpos["IMU"]],
    )
    np.testing.assert_array_equal(op["fb"], f[sel])
    from types import SimpleNamespace

    truth = cm.build_truth(
        SimpleNamespace(data=str(path)),
        base,
        dict(
            fb=f[sel],
            beta=op["beta"],
            df=f[1] - f[0],
            params=p,
            grid=base.grid_kwargs(p),
            seg=base.SEG,
        ),
    )
    assert truth is not None and abs(truth["Hs_actual"] - p["Hs_actual"]) < 1e-7
    np.savez(
        dest, **spec, truth_x=truth["x"], masks=truth["masks"], truth_Hs=truth["Hs"]
    )


def run(path):
    dest = CACHE / (stamp(path) + "-" + args.stage + ".csv")
    if dest.exists():
        return
    state, seed = group_id(path)
    rows = []
    with np.load(CACHE / (stamp(path) + ".npz")) as data, np.load(
        CACHE / "operators.npz"
    ) as op:
        fb, beta, h = op["fb"], op["beta"], op["h_all"]
        truth_x, masks, tHs = data["truth_x"], data["masks"], float(data["truth_Hs"])
        true_sys = cm.per_system_stats(truth_x, masks, beta, fb, min_share=0)
        methods = (
            [("MEM", 5)]
            if args.stage == "mem"
            else [("NNLS", 0.1), ("NNLS", 5), ("MLM", 5)]
        )
        for kind, m in CONDS:
            S = data[cond_name(kind, m)]
            for name, tau in methods:
                mod = cm.load_script(str(args.wm), cm.METHODS[name][0])
                with contextlib.redirect_stdout(io.StringIO()):
                    x, _, _ = mod.invert(fb, S, h, tau, base.M_EFF)
                assert np.isfinite(x).all() and x.min() >= 0
                hs = 4 * np.sqrt(x.sum() * (fb[1] - fb[0]))
                e = 100 * np.linalg.norm(x - truth_x) / np.linalg.norm(truth_x)
                for i, (a, b) in enumerate(
                    zip(cm.per_system_stats(x, masks, beta, fb), true_sys), 1
                ):
                    h_local = hs * np.sqrt(a["power"])
                    ht = tHs * np.sqrt(b["power"])
                    rows.append(
                        dict(
                            state=state,
                            kind=state.split("_")[-1],
                            seed=seed,
                            noise=kind,
                            mult=m,
                            model=name,
                            tau=tau if name == "NNLS" else np.nan,
                            system=i,
                            E=e,
                            Hs_total_true=tHs,
                            Hs_total=hs,
                            Hs_total_signed=relative(hs, tHs),
                            Hs_signed=relative(h_local, ht),
                            Tp_signed=relative(a["Tp"], b["Tp"]),
                            dir_signed=(a["mdir"] - b["mdir"] + 180) % 360 - 180,
                            spread_signed=a["spread"] - b["spread"],
                            share=a["power"],
                            true_share=b["power"],
                            missed=not np.isfinite(a["mdir"]),
                        )
                    )
    pd.DataFrame(rows).to_csv(dest, index=False)


if __name__ == "__main__":
    records = sorted(
        p for p in args.data.glob("seastate_*/sensordata_*") if group_id(p)[1] in SEEDS
    )
    assert len(records) == 120 and len({group_id(p)[0] for p in records}) == 30
    if args.stage == "prepare" and not (CACHE / "operators.npz").exists():
        p = records[0]
        cfg = cm.build_parser().parse_args(
            [
                "--data",
                str(p),
                "--repo",
                str(args.wm),
                "--model",
                "six_dof",
                "--out",
                str(OUT),
            ]
        )
        inp = cm.prepare(cfg, base)
        positions = base.sensor_positions(str(p / "sensor_info.csv"))[0]
        pos = [positions[c] for c in base.CHANNELS if c.startswith("P")] + [
            positions["IMU"]
        ]
        np.savez(
            CACHE / "operators.npz",
            fb=inp["fb"],
            beta=inp["beta"],
            h_all=inp["h_all"],
            positions=pos,
        )
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(prep if args.stage == "prepare" else run, p): p for p in records
        }
        for j, done in enumerate(as_completed(futures), 1):
            done.result()
            if j % 10 == 0:
                print(args.stage, j, "/", len(records), flush=True)
    if args.stage != "prepare":
        df = pd.concat(
            [
                pd.read_csv(CACHE / (stamp(p) + "-" + args.stage + ".csv"))
                for p in records
            ],
            ignore_index=True,
        )
        df.to_csv(
            OUT / f"scores-{args.stage}.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
