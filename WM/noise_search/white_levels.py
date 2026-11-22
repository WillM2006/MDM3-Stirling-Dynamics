"""Intermediate white-noise factors for MLM on the confirmation recordings."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import run_study as s
from confirm import processed


def run(path):
    state, seed = s.group_id(path)
    target = s.CACHE / (s.stamp(path) + "-levels.csv")
    if target.exists():
        return
    op = np.load(s.CACHE / "operators.npz")
    raw = s.load_streams(path)
    draw = s.draw_streams(raw, state, seed)
    x0 = processed(raw)
    x10 = processed(s.modified(raw, "white", 10, draw))
    mod = s.cm.load_script(str(s.args.wm), s.cm.METHODS["MLM"][0])
    rows = []
    if state == "A_wind" and seed == 2:
        np.testing.assert_allclose(
            x0 + np.sqrt(8 / 99) * (x10 - x0),
            processed(s.modified(raw, "white", 3, draw)),
            rtol=1e-10,
            atol=1e-10,
        )
    for m in [1, 2, 3, 5, 10]:
        samples = x0 + np.sqrt((m * m - 1) / 99) * (x10 - x0)
        f, S = s.base.welch_matrix(samples)
        mask = (f >= s.base.BAND[0]) & (f <= s.base.BAND[1])
        fb = f[mask]
        x, _, _ = mod.invert(fb, S[mask], op["h_all"], 5, s.base.M_EFF)
        F = x.sum(1)
        df = fb[1] - fb[0]
        rows.append(
            dict(
                state=state,
                seed=seed,
                mult=m,
                Hs_total=4 * np.sqrt(F.sum() * df),
                upper_var=F[fb >= 0.25].sum() * df,
                total_var=F.sum() * df,
            )
        )
    pd.DataFrame(rows).to_csv(target, index=False)


if __name__ == "__main__":
    paths = sorted(
        p
        for p in s.args.data.glob("seastate_*/sensordata_*")
        if s.group_id(p)[1] in [2, 12]
    )
    assert len(paths) == 60
    with ProcessPoolExecutor(s.args.jobs) as pool:
        list(pool.map(run, paths))
    pd.concat(
        [pd.read_csv(s.CACHE / (s.stamp(p) + "-levels.csv")) for p in paths]
    ).to_csv(s.OUT / "levels.csv", index=False)
