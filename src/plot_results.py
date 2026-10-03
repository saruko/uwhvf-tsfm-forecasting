"""
論文用図表の生成（run_stats.py の出力 plan1/results/*.csv を読む）

TVST / Ophthalmology Glaucoma の規定に合わせる：幅7インチ以下、Arial 8pt、RGB、300 dpi、
色覚多様性に配慮した配色（Okabe-Ito）、TIFF と PNG を出力。

Figure 1: 各モデル − 過去値の平均（Mean）の MAE 差と95%CI（k=3,4,5）
Figure 2: 予測期間別の MAE（k=3）
Figure 3: ベースライン重症度別の MAE 差（各モデル − Mean、k=3）
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": "#333333", "axes.linewidth": 0.6,
})

RES = Path("plan1/results")
FIG = Path("plan1/figures/v1")
BASELINES = ["LOCF", "MeanLast2", "SES_a0.5", "PLR", "ShrunkPLR"]
BLUE, GREY, ORANGE, VERMIL, GREEN, PURPLE = "#0072B2", "#7F7F7F", "#E69F00", "#D55E00", "#009E73", "#CC79A7"
LABEL = {
    "chronos-bolt-tiny": "Chronos-Bolt-Tiny", "chronos-bolt-base": "Chronos-Bolt-Base",
    "chronos2-uni": "Chronos-2 (univariate)", "chronos2-multi": "Chronos-2 (multivariate)",
    "timesfm25-uni": "TimesFM 2.5", "timesfm3-uni": "TimesFM 3.0 (univariate)",
    "timesfm3-multi": "TimesFM 3.0 (multivariate)", "moirai2-small-uni": "Moirai 2.0 small",
    "LOCF": "Last value (LOCF)", "MeanLast2": "Mean of last 2", "SES_a0.5": "Exp. smoothing (0.5)",
    "PLR": "Pointwise linear regression", "ShrunkPLR": "Shrunk PLR", "Mean": "Mean of past fields",
}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    png = FIG / f"{name}.png"
    fig.savefig(png, dpi=300)
    Image.open(png).convert("RGB").save(FIG / f"{name}.tif", dpi=(300, 300), compression="tiff_lzw")
    plt.close(fig)
    print(f"Saved {png} and .tif")


def model_order(comps):
    k3 = comps[comps["cohort"] == "k3"].set_index("model")["diff_MAE"]
    fm = sorted([m for m in k3.index if m not in BASELINES], key=lambda m: k3[m])
    return fm + [m for m in BASELINES if m in k3.index]


def figure1_forest(comps):
    order = model_order(comps)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.6), sharey=True)
    for ax, cohort, panel in zip(axes, ["k3", "k4", "k5"], "ABC"):
        sub = comps[comps["cohort"] == cohort].set_index("model").reindex(order)
        y = np.arange(len(order))[::-1]
        for yi, (m, r) in zip(y, sub.iterrows()):
            c = GREY if m in BASELINES else BLUE
            ax.errorbar(r["diff_MAE"], yi, xerr=[[r["diff_MAE"] - r["CI_low"]], [r["CI_high"] - r["diff_MAE"]]],
                        fmt="o" if m not in BASELINES else "s", color=c, ms=3.5, capsize=1.5, lw=1)
        ax.axvline(0, color="#333333", lw=0.6)
        ax.set_title(f"{panel}. k = {cohort[1]}", loc="left", fontweight="bold")
        ax.set_xlabel("MAE difference (dB)")
        ax.grid(axis="x", linestyle=":", alpha=0.6)
    axes[0].set_yticks(np.arange(len(order))[::-1])
    axes[0].set_yticklabels([LABEL[m] for m in order])
    fig.text(0.5, 0.005, "Difference from the mean of past fields (positive = worse than the mean). "
             "Blue circles, foundation models; grey squares, simple methods.", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "figure1_forest_vs_mean")


def figure2_leadtime(strata, comps):
    best_fm = [m for m in model_order(comps) if m not in BASELINES][:2]
    spec = [("Mean", "#000000", "o", "-"), ("SES_a0.5", ORANGE, "s", "--"), ("LOCF", GREEN, "^", "--"),
            ("PLR", VERMIL, "D", "--"), (best_fm[0], BLUE, "o", "-"), (best_fm[1], PURPLE, "v", "-")]
    sub = strata[(strata["cohort"] == "k3") & (strata["stratum"] == "lead_time")]
    groups = [g for g in ["<0.5", "0.5-1", "1-1.5", "1.5-2", ">=2"] if g in set(sub["group"])]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for m, c, mk, ls in spec:
        s = sub[sub["model"] == m].set_index("group").reindex(groups)
        ax.plot(range(len(groups)), s["MAE"], marker=mk, ls=ls, color=c, ms=3.5, lw=1, label=LABEL[m])
    n = sub[sub["model"] == "Mean"].set_index("group").reindex(groups)["n_eyes"]
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n(n = {int(v)})" for g, v in zip(groups, n)])
    ax.set_xlabel("Forecast horizon (years)")
    ax.set_ylabel("Mean absolute error (dB)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "figure2_mae_by_horizon_k3")


def figure3_severity(strata, comps):
    order = model_order(comps)
    sub = strata[(strata["cohort"] == "k3") & (strata["stratum"] == "severity")]
    sev = ["early", "moderate", "advanced"]
    mat = sub.pivot(index="model", columns="group", values="MAE_minus_Mean").reindex(order)[sev]
    n = sub[sub["model"] == "Mean"].set_index("group").reindex(sev)["n_eyes"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lim = np.nanmax(np.abs(mat.values))
    im = ax.imshow(mat.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(3))
    names = ["Early\n(MTD ≥ −6 dB)", "Moderate\n(−12 to −6 dB)", "Advanced\n(MTD < −12 dB)"]
    ax.set_xticklabels([f"{t}\nn = {int(v)}" for t, v in zip(names, n)])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[m] for m in order])
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("MAE difference vs. mean (dB)")
    fig.tight_layout()
    save(fig, "figure3_severity_k3")


def main():
    comps = pd.read_csv(RES / "comparisons_vs_mean.csv")
    strata = pd.read_csv(RES / "strata_mae.csv")
    figure1_forest(comps)
    figure2_leadtime(strata, comps)
    figure3_severity(strata, comps)


if __name__ == "__main__":
    main()
