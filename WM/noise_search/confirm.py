"""Independent two-seed confirmation and separation of white noise by sensor group."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
import contextlib, io
from pathlib import Path
import numpy as np
import pandas as pd
import run_study as s
from unittest.mock import patch


def processed(raw):
    with patch.object(np, "genfromtxt", side_effect=lambda p, **kw: raw[Path(p).stem]):
        return s.base.read_channels(".", s.base.CHANNELS)[1]


def run_record(path):
    out = s.CACHE / (s.stamp(path) + "-holdout.csv")
    if out.exists() and (s.CACHE / (s.stamp(path) + "-spectra.csv")).exists():
        return
    state, seed = s.group_id(path)
    op = np.load(s.CACHE / "operators.npz")
    fb, beta, h = op["fb"], op["beta"], op["h_all"]
    p = s.base.read_params(path)
    assert (
        p["depth"] == 15
        and p["seed"] == seed
        and p["n_bem"] == 100
        and p["n_freq"] == 6400
        and p["n_dir"] == 72
    )
    pos = s.base.sensor_positions(str(path / "sensor_info.csv"))[0]
    np.testing.assert_array_equal(
        op["positions"],
        [pos[c] for c in s.base.CHANNELS if c.startswith("P")] + [pos["IMU"]],
    )
    truth = s.cm.build_truth(
        SimpleNamespace(data=str(path)),
        s.base,
        dict(
            fb=fb,
            beta=beta,
            df=fb[1] - fb[0],
            params=p,
            grid=s.base.grid_kwargs(p),
            seg=s.base.SEG,
        ),
    )
    raw = s.load_streams(path)
    draw = s.draw_streams(raw, state, seed)
    X0 = processed(raw)
    X1 = processed(s.modified(raw, "white", 10, draw))
    out_rows = []
    groups = {
        "nominal": X0,
        "all": X1,
        "pressure": np.column_stack((X0[:, :3], X1[:, 3:])),
        "motion": np.column_stack((X1[:, :3], X0[:, 3:])),
    }
    chunks = []
    for group, X in groups.items():
        f, S = s.base.welch_matrix(X)
        band = (f >= s.base.BAND[0]) & (f <= s.base.BAND[1])
        np.testing.assert_array_equal(f[band], fb)
        for name, tau in [("MLM", 5), ("MEM", 5), ("NNLS", 0.1), ("NNLS", 5)]:
            mod = s.cm.load_script(str(s.args.wm), s.cm.METHODS[name][0])
            with contextlib.redirect_stdout(io.StringIO()):
                x, _, _ = mod.invert(fb, S[band], h, tau, s.base.M_EFF)
            assert np.isfinite(x).all() and x.min() >= 0
            F = x.sum(1)
            trueF = truth["x"].sum(1)
            hs = 4 * np.sqrt(x.sum() * (fb[1] - fb[0]))
            e = 100 * np.linalg.norm(x - truth["x"]) / np.linalg.norm(truth["x"])
            for i, (a, b) in enumerate(
                zip(s.cm.per_system_stats(x, truth["masks"], beta, fb), truth["sys"]), 1
            ):
                theta = (a["mdir"] - b["mdir"] + 180) % 360 - 180
                out_rows.append(
                    dict(
                        state=state,
                        seed=seed,
                        group=group,
                        model=name,
                        tau=tau if name == "NNLS" else np.nan,
                        system=i,
                        Hs_total_signed=s.relative(hs, truth["Hs"]),
                        Hs_signed=s.relative(
                            hs * np.sqrt(a["power"]), truth["Hs"] * np.sqrt(b["power"])
                        ),
                        E=e,
                        Tp_signed=s.relative(a["Tp"], b["Tp"]),
                        dir_signed=theta,
                        spread_signed=a["spread"] - b["spread"],
                        missed=not np.isfinite(a["mdir"]),
                        top_band_share=F[fb >= 0.25].sum() / F.sum(),
                        true_top_band_share=trueF[fb >= 0.25].sum() / trueF.sum(),
                        upper_variance=F[fb >= 0.25].sum() * (fb[1] - fb[0]),
                        total_variance=F.sum() * (fb[1] - fb[0]),
                    )
                )
            if name == "MLM":
                chunks.extend(
                    dict(
                        state=state,
                        seed=seed,
                        group=group,
                        f=freq,
                        estimate=est,
                        truth=t,
                    )
                    for freq, est, t in zip(fb, F, trueF)
                )
    pd.DataFrame(out_rows).to_csv(out, index=False)
    pd.DataFrame(chunks).to_csv(s.CACHE / (s.stamp(path) + "-spectra.csv"), index=False)


if __name__ == "__main__":
    paths = sorted(
        p
        for p in s.args.data.glob("seastate_*/sensordata_*")
        if s.group_id(p)[1] in [2, 12]
    )
    assert len(paths) == 60
    with ProcessPoolExecutor(s.args.jobs) as pool:
        futures = [pool.submit(run_record, p) for p in paths]
        for j, done in enumerate(as_completed(futures), 1):
            done.result()
            if j % 10 == 0:
                print(j, "/", len(paths), flush=True)
    for suf in ("holdout", "spectra"):
        df = pd.concat(
            [pd.read_csv(s.CACHE / (s.stamp(p) + "-" + suf + ".csv")) for p in paths],
            ignore_index=True,
        )
        df.to_csv(
            s.OUT / ("scores-" + suf + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
