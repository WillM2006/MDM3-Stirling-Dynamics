"""Cross-check the archive/metric linkage and published case A without selecting a prior."""

import contextlib, io
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import run_study as s

op = np.load(s.CACHE / "operators.npz")
ref = pd.read_csv(s.args.wm / "output/data/inversion_runs.csv").set_index(
    ["state", "run"]
)


def check(path):
    state, seed = s.group_id(path)
    cached = s.CACHE / (s.stamp(path) + ".npz")
    if cached.exists():
        z = np.load(cached)
        S = z["nominal_1"]
        xt = z["truth_x"]
        Hs = float(z["truth_Hs"])
    else:
        f, S = s.base.welch_matrix(s.base.read_channels(path, s.base.CHANNELS)[1])
        S = S[(f >= s.base.BAND[0]) & (f <= s.base.BAND[1])]
        from types import SimpleNamespace

        par = s.base.read_params(path)
        fb = op["fb"]
        tr = s.cm.build_truth(
            SimpleNamespace(data=str(path)),
            s.base,
            dict(
                fb=fb,
                beta=op["beta"],
                df=fb[1] - fb[0],
                params=par,
                grid=s.base.grid_kwargs(par),
                seg=s.base.SEG,
            ),
        )
        xt, Hs = tr["x"], tr["Hs"]
    r = ref.loc[(state, path.name)]
    rows = []
    for model, h in (
        [("capytaine", np.load(s.CACHE / "cap-h.npy")), ("six_dof", op["h_all"])]
        if state == "A_wind"
        else [("capytaine", np.load(s.CACHE / "cap-h.npy"))]
    ):
        methods = [("NNLS", 0.1), ("MLM", 5)]
        if state == "A_wind" and model == "six_dof":
            methods.extend([("MEM", 5), ("NNLS", 5)])
        for name, tau in methods:
            mod = s.cm.load_script(str(s.args.wm), s.cm.METHODS[name][0])
            with contextlib.redirect_stdout(io.StringIO()):
                x, _, _ = mod.invert(op["fb"], S, h, tau, 2.5)
            F = x.sum(1)
            hs = 4 * np.sqrt(F.sum() * (op["fb"][1] - op["fb"][0]))
            mdir, spr = s.cm.circ_stats(x.sum(0) / x.sum(), op["beta"])
            E = 100 * np.linalg.norm(x - xt) / np.linalg.norm(xt)
            rows.append(
                dict(
                    state=state,
                    seed=seed,
                    model=model,
                    method=name,
                    tau=tau,
                    truth_diff=Hs - r.true_Hs,
                    git_E_diff=E - r[name + "_E_err"],
                    git_Hs_diff=hs - r[name + "_Hs"],
                    Hs=hs,
                    true_Hs=Hs,
                    E=E,
                    mdir=mdir,
                )
            )
    return rows


if __name__ == "__main__":
    p = s.args.data / "seastate_A_wind/sensordata_0"
    args = s.cm.build_parser().parse_args(
        [
            "--data",
            str(p),
            "--repo",
            str(s.args.wm),
            "--out",
            str(s.OUT),
            "--model",
            "capytaine",
        ]
    )
    ih = s.cm.prepare(
        args,
        s.base,
        rao=dict(np.load(s.args.wm / "output/cache/rao_cache_depth15.npz")),
    )
    np.save(s.CACHE / "cap-h.npy", ih["h_all"])
    paths = sorted(
        p
        for p in s.args.data.glob("seastate_*/sensordata_*")
        if s.group_id(p)[0] == "A_wind" or s.group_id(p)[1] in s.SEEDS
    )
    assert sum(s.group_id(p)[0] == "A_wind" for p in paths) == 20
    with ProcessPoolExecutor(s.args.jobs) as pool:
        rows = [r for batch in pool.map(check, paths) for r in batch]
    d = pd.DataFrame(rows)
    d.loc[d.model != "capytaine", ["git_E_diff", "git_Hs_diff"]] = np.nan
    d.to_csv(s.OUT / "baseline-validation.csv", index=False)
    worst = (
        d[d.model == "capytaine"][["truth_diff", "git_E_diff", "git_Hs_diff"]]
        .abs()
        .max()
    )
    print(worst)
    assert (worst < [0.000006, 0.0005, 0.000006]).all()
    a = d.query("model=='six_dof' & state=='A_wind'").copy()
    a["realised_height"] = 100 * abs(a.Hs / a.true_Hs - 1)
    a["nominal_height"] = 100 * abs(a.Hs - 1)
    a["direction"] = abs((a.mdir - 15 + 180) % 360 - 180)
    print(
        a.groupby(["method", "tau"])[
            ["realised_height", "nominal_height", "direction", "E"]
        ].median()
    )
