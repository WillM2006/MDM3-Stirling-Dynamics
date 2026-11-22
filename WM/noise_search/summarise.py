"""Summarise paired records and draw the two report figures. No refitting."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out


def read(stem):
    compressed = out / (stem + ".csv.gz")
    return pd.read_csv(compressed if compressed.exists() else out / (stem + ".csv"))


def method_names(df):
    return np.select(
        [df.model == "MEM", df.model == "MLM", df.tau == 0.1],
        ["MEM", "MLM", "Bayes 0.1"],
        default="Bayes 5",
    )


d = pd.concat([read("scores-fast"), read("scores-mem")], ignore_index=True)
h = read("scores-holdout")
l = read("levels")
spectra = read("scores-spectra")
for a in (d, h):
    a["method"] = method_names(a)
    for dest, src in [
        ("Hs", "Hs_signed"),
        ("Tp", "Tp_signed"),
        ("direction", "dir_signed"),
        ("spread", "spread_signed"),
        ("total_Hs", "Hs_total_signed"),
    ]:
        a[dest] = a[src].abs()
assert (
    len(d.drop_duplicates(["method", "state", "seed", "noise", "mult"])) == 4 * 120 * 7
)
assert len(h.drop_duplicates(["method", "state", "seed", "group"])) == 4 * 60 * 4
assert set(d.seed).isdisjoint(h.seed)
assert not d.duplicated(["method", "state", "seed", "noise", "mult", "system"]).any()
assert not h.duplicated(["method", "state", "seed", "group", "system"]).any()
assert np.isfinite(d[["Hs", "E"]]).all().all()
assert (d.missed == d.direction.isna()).all() and (h.missed == h.direction.isna()).all()
keys = ["method", "noise", "mult"]
measures = ["Hs", "Tp", "direction", "spread", "total_Hs", "E"]


def each(a, q):
    return a[a.system == 1] if q in ("E", "total_Hs") else a


table = pd.concat(
    [each(d, q).groupby(keys)[q].median() for q in measures]
    + [d.groupby(keys).missed.sum().rename("misses")],
    axis=1,
).reset_index()
table.to_csv(out / "primary-summary.csv", index=False)


# Estimate a typical within-state change. Pair each system with its own original, summarise within
# each state, and bootstrap the states within sea type. The seed sensitivity is checked separately.
def paired_state_summary(df, treatment, basevalue, columns):
    comparisons = []
    cases = []
    pair = ["method", "state", "seed", "system"]
    for col in columns:
        v = each(df, col)
        baseline = v[v[treatment] == basevalue].set_index(pair)[col]
        other = (
            v[v[treatment] != basevalue]
            .join(baseline.rename("baseline"), on=pair, validate="many_to_one")
            .copy()
        )
        other["change"] = other[col] - other.baseline
        for (method, condition), sub in other.groupby(["method", treatment]):
            states = sub.groupby("state").change.median().dropna()
            for state, val in states.items():
                cases.append(
                    dict(
                        method=method,
                        condition=condition,
                        metric=col,
                        state=state,
                        change=val,
                    )
                )
            rng = np.random.default_rng(71023)
            samples = []
            for _, sr in states.groupby(states.index.map(lambda x: x.split("_")[-1])):
                samples.append(
                    rng.choice(sr.to_numpy(), size=(10000, len(sr)), replace=True)
                )
            boot = np.median(np.concatenate(samples, axis=1), axis=1)
            by_seed = sub.groupby("seed").apply(
                lambda z: z.groupby("state").change.median().median(),
                include_groups=False,
            )
            comparisons.append(
                dict(
                    method=method,
                    condition=condition,
                    metric=col,
                    change=states.median(),
                    ci_low=np.quantile(boot, 0.025),
                    ci_high=np.quantile(boot, 0.975),
                    states_worse=(states > 0).sum(),
                    states=len(states),
                    min_seed=by_seed.min(),
                    max_seed=by_seed.max(),
                    matched=sub.change.notna().sum(),
                )
            )
    return pd.DataFrame(comparisons), pd.DataFrame(cases)


d["condition"] = d.noise + "_" + d.mult.astype(str)
pr, pc = paired_state_summary(d, "condition", "nominal_1", measures)
pr.to_csv(out / "primary-paired.csv", index=False)
hr, hc = paired_state_summary(h, "group", "nominal", measures)
hr.to_csv(out / "confirmation-paired.csv", index=False)
pd.concat([pc.assign(study="main"), hc.assign(study="confirmation")]).to_csv(
    out / "state-changes.csv.gz",
    index=False,
    compression={"method": "gzip", "mtime": 0},
)
hq = h[h.system == 1].copy()
pair = ["method", "state", "seed"]
baseline = hq[hq.group == "nominal"].set_index(pair)
for k in ["Hs_total_signed", "total_variance", "upper_variance"]:
    hq = hq.join(baseline[k].rename(k + "_base"), on=pair, validate="many_to_one")
hq["height_change"] = 100 * (
    (100 + hq.Hs_total_signed) / (100 + hq.Hs_total_signed_base) - 1
)
hq["extra_upper_fraction"] = (hq.upper_variance - hq.upper_variance_base) / (
    hq.total_variance - hq.total_variance_base
)
hq["added_variance"] = hq.total_variance - hq.total_variance_base
hold_summary = pd.concat(
    [
        hq.groupby(["method", "group"])[
            [
                "height_change",
                "Hs_total_signed",
                "E",
                "top_band_share",
                "added_variance",
                "extra_upper_fraction",
            ]
        ].median(),
        h.groupby(["method", "group"])[["Hs", "Tp", "direction", "spread"]].median(),
        h.groupby(["method", "group"]).missed.sum().rename("misses"),
    ],
    axis=1,
)
hold_summary.to_csv(out / "confirmation-summary.csv")
assert len(l) == 300 and len(spectra) == 60 * 4 * 53
base = l[l.mult == 1].set_index(["state", "seed"])
l = l.join(
    base[["Hs_total", "upper_var", "total_var"]], on=["state", "seed"], rsuffix="_base"
)
l["height_change"] = 100 * (l.Hs_total / l.Hs_total_base - 1)
l["upper_fraction"] = (l.upper_var - l.upper_var_base) / (
    l.total_var - l.total_var_base
)
lq = l.groupby("mult").height_change.quantile([0.25, 0.5, 0.75]).unstack()
lq.columns = ["q25", "median", "q75"]
lq["median_upper_fraction"] = l.groupby("mult").upper_fraction.median()
lq.to_csv(out / "dose-summary.csv")

# Check the all-channel confirmation independently against the intermediate-level implementation.
cross = (
    hq[(hq.method == "MLM") & (hq.group == "all")]
    .set_index(["state", "seed"])
    .sort_index()
)
np.testing.assert_allclose(
    cross.height_change,
    l[l.mult == 10].set_index(["state", "seed"]).sort_index().height_change,
    rtol=1e-9,
    atol=1e-8,
)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "pdf.fonttype": 42,
    }
)
colors = {"MLM": "#a53d16", "Bayes 5": "#24549c", "MEM": "#087360"}
names = ["MLM", "Bayes 5", "MEM"]
display = {"MLM": "MLM", "Bayes 5": "Bayesian NNLS (τ = 5)", "MEM": "MEM"}
labels = ["Original", "Slow drift", "Clock offset", "White noise"]
settings = [("nominal", 1), ("drift", 10), ("clock", 10), ("white", 10)]
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
for ax, (q, title) in zip(
    axs,
    [
        ("Hs", "Significant wave height error (%)"),
        ("direction", "Mean direction error (°)"),
        ("spread", "Directional spread error (°)"),
    ],
):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
    for i, n in enumerate(names):
        for j, (k, m) in enumerate(settings):
            val = table.query("method==@n & noise==@k & mult==@m")[q].iloc[0]
            ax.plot(
                val,
                j + (i - 1) * 0.19,
                marker=["s", "o", "D"][i],
                color=colors[n],
                markersize=6,
            )
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.5, -0.6)
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=0.22)
    ax.tick_params(length=0, pad=5)
fig.suptitle(
    "Recovery at ten times the nominal sensor-error amplitude",
    x=0.03,
    ha="left",
    fontsize=15,
    fontweight="bold",
)
handles = [
    Line2D(
        [], [], marker=["s", "o", "D"][i], ls="none", color=colors[n], label=display[n]
    )
    for i, n in enumerate(names)
]
fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False)
for ext in ["png", "pdf"]:
    fig.savefig(out / f"noise-types.{ext}", dpi=190, bbox_inches="tight")
plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
ax = axs[0]
x = lq.index.to_numpy()
ax.fill_between(x, lq.q25, lq.q75, color="#c8e0e9", label="Middle 50% of records")
ax.plot(x, lq["median"], "o-", color="#17506e", label="Median")
ax.axhline(0, color="#555", lw=0.7)
ax.set_xticks(x)
ax.set_xlabel("White-noise amplitude (multiple of nominal)")
ax.set_ylabel("Change in estimated significant wave height (%)")
ax.set_title("Across 60 fresh recordings", loc="left", fontweight="bold", fontsize=12)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax = axs[1]
# Use the single-system example closest to the full confirmation sample's median
# height change. Its spectral shape plays no part in the selection.
single = l[(l.mult == 10) & l.state.str.endswith(("wind", "swell"))]
example = single.loc[(single.height_change - lq.loc[10, "median"]).abs().idxmin()]
sample = spectra[(spectra.state == example.state) & (spectra.seed == example.seed)]
for name, key, color, style in [
    ("Reference", "truth", "#282828", "--"),
    ("Original MLM", "nominal", "#24549c", "-"),
    ("MLM with 10× white noise", "all", "#a53d16", "-"),
]:
    ss = sample[sample.group == ("nominal" if key == "truth" else key)]
    ax.plot(
        ss.f,
        ss.truth if key == "truth" else ss.estimate,
        style,
        color=color,
        lw=1.9,
        label=name,
    )
ax.axvspan(0.25, 0.31, color="#a53d16", alpha=0.08)
ax.set_title(
    f"{example.state.replace('_', ' ')} (seed {example.seed}, height +{example.height_change:.1f}%)",
    loc="left",
    fontweight="bold",
    fontsize=12,
)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Surface-elevation spectrum (m²/Hz)")
ax.set_xlim(0.05, 0.31)
ax.set_ylim(bottom=0)
ax.legend(frameon=False, fontsize=8)
for ax in axs:
    ax.grid(axis="y", alpha=0.22)
fig.suptitle(
    "Where the extra wave height in MLM comes from",
    x=0.03,
    ha="left",
    fontsize=15,
    fontweight="bold",
)
for ext in ["png", "pdf"]:
    fig.savefig(out / f"white-noise-height.{ext}", dpi=190, bbox_inches="tight")
plt.close(fig)
