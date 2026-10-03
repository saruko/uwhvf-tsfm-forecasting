"""
解析計画 v2 の図（TVST 規定：幅 7 インチ以下、Arial 8pt、RGB、300 dpi、色覚多様性に配慮、TIFF と PNG）
Figure 1：全手法の基準との差（h = 1、k まとめ）と同等性マージン
Figure 2：k 別（h = 1）の基準との差
Figure 3：予測の遠さ（年数）別の基準との差
Figure 4：単発の目標と平滑化した目標の MAE、ノイズの床
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": "#333333", "axes.linewidth": 0.6,
})
RES = Path("plan1/results/v2")
FIG = Path("plan1/figures/v2")
REF = json.load(open(RES / "reference_selection.json"))["reference"]
LABEL = {
    "Mean": "Mean of past fields", "MeanDrift": "Mean + population drift", "MeanLast2": "Mean of last 2",
    "SES_a0.5": "Exponential smoothing", "LOCF": "Last observation", "PLR": "PLR (time)", "PLR_index": "PLR (test index)",
    "Mixed": "Mixed model (empirical Bayes)", "Ridge": "Ridge regression", "GRU": "GRU",
    "chronos2-multi-ft": "Chronos-2, fine-tuned", "chronos2-multi": "Chronos-2, zero-shot (multivariate)",
    "chronos2-multi-time": "Chronos-2, zero-shot + time", "chronos2-uni": "Chronos-2, zero-shot (univariate)",
    "chronos-bolt-tiny": "Chronos-Bolt-Tiny", "chronos-bolt-base": "Chronos-Bolt-Base", "timesfm25-uni": "TimesFM 2.5",
    "timesfm3-uni": "TimesFM 3.0 (univariate)", "timesfm3-multi": "TimesFM 3.0 (multivariate)", "moirai2-small-uni": "Moirai 2.0 small",
}
# Okabe-Ito
KEY = [("Mean", "#000000", "o", "--"), ("SES_a0.5", "#E69F00", "s", "--"), ("Mixed", "#009E73", "D", "-"),
       ("Ridge", "#0072B2", "^", "-"), ("GRU", "#56B4E9", "v", "-"), ("chronos2-multi-ft", "#D55E00", "P", "-"),
       ("chronos2-multi", "#CC79A7", "X", ":"), ("timesfm25-uni", "#999999", "o", ":")]
TRAINED = {"Mixed", "Ridge", "GRU", "chronos2-multi-ft", "MeanDrift"}
ZEROSHOT = {"chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time",
            "timesfm25-uni", "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300)
    Image.open(FIG / f"{name}.png").convert("RGB").save(FIG / f"{name}.tif", dpi=(300, 300), compression="tiff_lzw")
    plt.close(fig)
    print("saved", name)


def fig1_by_k():
    c = pd.read_csv(RES / "cells_k_h.csv")
    c = c[(c.h == 1)]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    offs = np.linspace(-0.36, 0.36, len(KEY))
    for (m, col, mk, ls), o in zip(KEY, offs):
        s = c[c.method == m].sort_values("k")
        if s.empty or m == REF:
            continue
        ax.errorbar(s.k + o, s["diff"], yerr=[s["diff"] - s.lo95, s.hi95 - s["diff"]], color=col, marker=mk, ls=ls,
                    ms=3, lw=0.9, capsize=1.2, label=LABEL[m])
    ax.axhline(0, color="#333333", lw=0.6)
    ax.axhspan(-0.1, 0.1, color="#DDDDDD", alpha=0.5, lw=0, label="Equivalence margin (±0.1 dB)")
    n = c[c.method == KEY[0][0]].sort_values("k").n.to_numpy()
    ax.set_xticks(range(3, 11))
    ax.set_xticklabels([f"{k}\n(n = {v})" for k, v in zip(range(3, 11), n)])
    ax.set_xlabel("Number of input tests (k)")
    ax.set_ylabel(f"MAE difference vs. {LABEL[REF].lower()} (dB)")
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    save(fig, "figure2_by_k")


def fig2_by_years():
    s = pd.read_csv(RES / "strata_vs_reference.csv")
    s = s[s.stratum == "year_bin"]
    groups = ["<1.5 y", "1.5-2.5 y", ">=2.5 y"]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    offs = np.linspace(-0.3, 0.3, len(KEY))
    for (m, col, mk, ls), o in zip(KEY, offs):
        d = s[s.method == m].set_index("group").reindex(groups)
        if d["diff"].isna().all():
            continue
        x = np.arange(3) + o
        ax.errorbar(x, d["diff"], yerr=[d["diff"] - d.lo95, d.hi95 - d["diff"]], color=col, marker=mk, ls="none",
                    ms=3, lw=0.9, capsize=1.2, label=LABEL[m])
    ax.axhline(0, color="#333333", lw=0.6)
    ax.axhspan(-0.1, 0.1, color="#DDDDDD", alpha=0.5, lw=0)
    n = s[s.method == KEY[0][0]].set_index("group").reindex(groups).n
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{g.replace('y', 'years').replace('-', '–').replace('>=', '≥')}\n(n = {int(v)})" for g, v in zip(groups, n)])
    ax.set_xlabel("Time from last input test to target test")
    ax.set_ylabel(f"MAE difference vs. {LABEL[REF].lower()} (dB)")
    ax.grid(axis="y", ls=":", alpha=0.6)
    ax.legend(ncol=3, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    save(fig, "figure3_by_years")


def fig3_forest():
    a = pd.read_csv(RES / "all_methods_h1_vs_reference.csv").sort_values("diff", ascending=False)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    y = np.arange(len(a))
    for yi, (_, r) in zip(y, a.iterrows()):
        col = "#D55E00" if r.method in TRAINED else ("#0072B2" if r.method in ZEROSHOT else "#555555")
        ax.errorbar(r["diff"], yi, xerr=[[r["diff"] - r.lo95], [r.hi95 - r["diff"]]], fmt="o", color=col, ms=3, capsize=1.2, lw=0.9)
    ax.axvspan(-0.1, 0.1, color="#DDDDDD", alpha=0.5, lw=0)
    ax.axvline(0, color="#333333", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL.get(m, m) for m in a.method])
    ax.set_xlabel(f"MAE difference vs. {LABEL[REF].lower()} (dB)")
    ax.grid(axis="x", ls=":", alpha=0.6)
    fig.text(0.01, 0.005, "Orange, trained on the training folds; blue, zero-shot foundation models; grey, simple methods. "
             "Shaded band, equivalence margin.", fontsize=6)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "figure1_all_methods")


def fig4_smoothed():
    s = pd.read_csv(RES / "smoothed_target.csv").set_index("method")
    nf = pd.read_csv(RES / "noise_floor.csv").iloc[0]
    meth = [m for m, *_ in KEY if m in s.index] + ([REF] if REF not in [m for m, *_ in KEY] else [])
    single = pd.read_csv(RES / "all_methods_h1_vs_reference.csv").set_index("method").MAE_method
    ref_single = pd.read_csv(RES / "all_methods_h1_vs_reference.csv").MAE_reference.iloc[0]
    single[REF] = ref_single
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    x = np.arange(len(meth))
    ax.bar(x - 0.18, [single[m] for m in meth], 0.36, color="#999999", label="Single next test (k = 3–10)")
    ax.bar(x + 0.18, [s.loc[m, "MAE_smoothed"] for m in meth], 0.36, color="#0072B2", label="Mean of next two tests")
    ax.axhline(nf["floor"], color="#D55E00", ls="--", lw=0.9, label=f"Approximate noise floor ({nf['floor']:.2f} dB)")
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(m, m) for m in meth], rotation=35, ha="right")
    ax.set_ylabel("Mean absolute error (dB)")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.grid(axis="y", ls=":", alpha=0.6)
    fig.tight_layout()
    save(fig, "figure4_smoothed_target")


if __name__ == "__main__":
    fig1_by_k(); fig2_by_years(); fig3_forest(); fig4_smoothed()
