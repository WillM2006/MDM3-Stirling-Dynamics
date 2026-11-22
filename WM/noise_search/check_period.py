"""Rescore the same fitted peak periods against input periods and realised Welch peaks."""

import numpy as np
import pandas as pd
import run_study as s


def main():
    f = np.load(s.CACHE / "operators.npz")["fb"]
    references = []
    for path in s.args.data.glob("seastate_*/sensordata_*"):
        state, seed = s.group_id(path)
        if seed not in s.SEEDS:
            continue
        with np.load(s.CACHE / (s.stamp(path) + ".npz")) as data:
            inputs = pd.read_csv(path / "systems.csv").Tp
            for i, (mask, nominal) in enumerate(
                zip(data["masks"], inputs, strict=True), 1
            ):
                ref_peak = f[np.argmax(np.where(mask, data["truth_x"], 0).sum(1))]
                references.append((state, seed, i, nominal, 1 / ref_peak))
    refs = pd.DataFrame(
        references, columns=["state", "seed", "system", "input", "realised"]
    )
    assert len(refs) == 184
    scores = []
    for stage in ("fast", "mem"):
        file = s.OUT / f"scores-{stage}.csv.gz"
        scores.append(pd.read_csv(file if file.exists() else file.with_suffix("")))
    scores = pd.concat(scores).merge(
        refs, on=["state", "seed", "system"], validate="many_to_one"
    )
    scores["estimated"] = scores.realised * (1 + scores.Tp_signed / 100)
    scores["input_error"] = abs(100 * (scores.estimated / scores.input - 1))
    scores["realised_error"] = scores.Tp_signed.abs()
    observed = scores.estimated.notna()
    f_peak = 1 / scores.loc[observed, "estimated"]
    np.testing.assert_allclose(
        f_peak, np.round(f_peak / (f[1] - f[0])) * (f[1] - f[0]), atol=1e-12
    )
    scores["upper_band"] = (1 / scores.estimated >= 0.25 - 1e-12) & observed
    scores.groupby(["model", "tau", "noise", "mult"], dropna=False).agg(
        input_error=("input_error", "median"),
        realised_error=("realised_error", "median"),
        upper_peaks=("upper_band", "sum"),
        recovered=("estimated", "count"),
    ).to_csv(s.OUT / "peak-reference-check.csv")


if __name__ == "__main__":
    main()
