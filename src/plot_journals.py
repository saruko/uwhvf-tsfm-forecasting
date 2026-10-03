"""
投稿先ごとの図（BJO など）。TVST 版の図（plot_v2.py、figures/v2/）は変更しない。

各誌の規定（plan1/paper/*_requirements.md）に共通して合わせること：
  - グラフは線画扱い → ベクター（EPS、PDF）と 1200 dpi の TIFF を出す（PNG は原稿への埋め込みと確認用、300 dpi）
  - 文字は Arial、仕上がりで 8 pt 以上。幅は 174 mm 以下。線は 0.3 pt 以上
  - 図の中に題や説明文を入れない（凡例の記号の説明は可）。背景のグリッドは描かない
  - 色だけで区別しない（BJO の冊子は白黒）。記号の形と線種でも区別する
  - EPS は透明を扱えないので、塗りは不透明の薄い灰色にする

実行：plan1/.venv/Scripts/python.exe plan1/src/plot_journals.py [bjo]   （作業ディレクトリは research_protocol_ML）
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RES = Path("plan1/results/v2")
REF = json.load(open(RES / "reference_selection.json"))["reference"]
MM = 1 / 25.4  # inch
MAX_W = 174 * MM
BAND = "#E6E6E6"  # 同等性マージンの帯（不透明）

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": "#000000", "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 0.9,
    "ps.fonttype": 42, "pdf.fonttype": 42,  # フォントを埋め込む
})

LABEL = {
    "Mean": "Mean of past fields", "MeanDrift": "Mean + population drift", "MeanLast2": "Mean of last 2",
    "SES_a0.5": "Exponential smoothing", "LOCF": "Last observation", "PLR": "PLR (time)", "PLR_index": "PLR (test order)",
    "Mixed": "Mixed model", "Ridge": "Ridge regression", "GRU": "GRU",
    "chronos2-multi-ft": "Chronos-2, fine-tuned", "chronos2-multi": "Chronos-2, zero-shot (multivariate)",
    "chronos2-multi-time": "Chronos-2, zero-shot + time", "chronos2-uni": "Chronos-2, zero-shot (univariate)",
    "chronos-bolt-tiny": "Chronos-Bolt-Tiny", "chronos-bolt-base": "Chronos-Bolt-Base", "timesfm25-uni": "TimesFM 2.5",
    "timesfm3-uni": "TimesFM 3.0 (univariate)", "timesfm3-multi": "TimesFM 3.0 (multivariate)", "moirai2-small-uni": "Moirai 2.0 small",
    "timesfm25-uni-ft": "TimesFM 2.5, fine-tuned, full*", "timesfm25-uni-ftlora": "TimesFM 2.5, fine-tuned, LoRA*",
}
ZEROSHOT = {"chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time",
            "timesfm25-uni", "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni"}
TRAINED = {"Mixed", "Ridge", "GRU"}
FINETUNED = {"chronos2-multi-ft", "timesfm25-uni-ft", "timesfm25-uni-ftlora"}
# 図 1 の群：記号の形・塗り・色（Okabe-Ito）。白黒でも形と塗りで区別できる
GROUP_STYLE = {
    "Fine-tuned foundation model": dict(marker="D", mfc="#D55E00", mec="#D55E00", color="#D55E00"),
    "Trained model": dict(marker="s", mfc="#0072B2", mec="#0072B2", color="#0072B2"),
    "Simple method": dict(marker="^", mfc="#000000", mec="#000000", color="#000000"),
    "Zero-shot foundation model": dict(marker="o", mfc="white", mec="#555555", color="#555555"),
}
# 図 2・3 の手法：色・記号・線種
KEY = [("Mean", "#000000", "o", (0, (4, 2))), ("SES_a0.5", "#E69F00", "s", (0, (4, 2))), ("Mixed", "#009E73", "D", "-"),
       ("Ridge", "#0072B2", "^", "-"), ("GRU", "#56B4E9", "v", "-"), ("chronos2-multi-ft", "#D55E00", "P", "-"),
       ("chronos2-multi", "#CC79A7", "X", (0, (1, 1.5))), ("timesfm25-uni", "#999999", "o", (0, (1, 1.5)))]
OPEN = {"timesfm25-uni"}  # 白抜きの記号


def group(m):
    if m in FINETUNED:
        return "Fine-tuned foundation model"
    if m in ZEROSHOT:
        return "Zero-shot foundation model"
    if m in TRAINED:
        return "Trained model"
    return "Simple method"


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.eps", format="eps")
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}_tmp.png", dpi=1200)
    Image.open(out / f"{name}_tmp.png").convert("RGB").save(out / f"{name}.tif", dpi=(1200, 1200), compression="tiff_lzw")
    (out / f"{name}_tmp.png").unlink()
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"saved {out / name}  {w / MM:.0f} x {h / MM:.0f} mm")


def fig_all_methods(out, prefix="Figure"):
    a = pd.read_csv(RES / "all_methods_h1_vs_reference.csv")[["method", "diff", "lo95", "hi95"]]
    extra = []
    for tag in ("timesfm_ft", "timesfm_ftlora"):
        r = pd.read_csv(RES / f"posthoc_{tag}.csv")
        r = r[(r.k == "3-10 pooled") & (r.h == 1) & (r.comparator == REF)].iloc[0]
        extra.append(dict(method="timesfm25-uni-" + tag.split("_")[1], diff=r["diff"], lo95=r.lo95, hi95=r.hi95))
    a = pd.concat([a, pd.DataFrame(extra)], ignore_index=True).sort_values("diff", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(MAX_W, 120 * MM))
    ax.axvspan(-0.1, 0.1, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color="#000000", lw=0.6, zorder=1)
    for yi, r in a.iterrows():
        st = GROUP_STYLE[group(r.method)]
        ax.errorbar(r["diff"], yi, xerr=[[r["diff"] - r.lo95], [r.hi95 - r["diff"]]], fmt=st["marker"], ms=4,
                    mfc=st["mfc"], mec=st["mec"], ecolor=st["color"], elinewidth=0.9, capsize=1.5, mew=0.8, zorder=3)
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels([LABEL[m] for m in a.method])
    ax.set_ylim(-0.7, len(a) - 0.3)
    ax.set_xlabel("Difference in MAE from mean + population drift (dB)")
    handles = [plt.Line2D([], [], ls="none", ms=4, mew=0.8, **{k: v for k, v in st.items() if k != "color"}) for st in GROUP_STYLE.values()]
    ax.legend(handles, GROUP_STYLE.keys(), loc="upper right", frameon=False, handletextpad=0.3)
    fig.tight_layout()
    save(fig, out, f"{prefix}1")


def fig_by_k(out, prefix="Figure"):
    c = pd.read_csv(RES / "cells_k_h.csv")
    c = c[c.h == 1]
    fig, ax = plt.subplots(figsize=(MAX_W, 115 * MM))
    ax.axhspan(-0.1, 0.1, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color="#000000", lw=0.6, zorder=1)
    offs = np.linspace(-0.36, 0.36, len(KEY))
    for (m, col, mk, ls), o in zip(KEY, offs):
        s = c[c.method == m].sort_values("k")
        ax.errorbar(s.k + o, s["diff"], yerr=[s["diff"] - s.lo95, s.hi95 - s["diff"]], color=col, marker=mk, ls=ls,
                    ms=3.5, lw=0.9, capsize=1.2, mfc="white" if m in OPEN else col, mew=0.8, label=LABEL[m], zorder=3)
    n = c[c.method == KEY[0][0]].sort_values("k").n.to_numpy()
    ax.set_xticks(range(3, 11))
    ax.set_xticklabels([f"{k}\n(n = {v:,})" for k, v in zip(range(3, 11), n)])
    ax.set_xlim(2.45, 10.55)
    ax.set_xlabel("Number of input tests (k)")
    ax.set_ylabel("Difference in MAE from\nmean + population drift (dB)")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.2)
    fig.tight_layout()
    save(fig, out, f"{prefix}2")


def fig_by_years(out, prefix="Figure"):
    s = pd.read_csv(RES / "strata_vs_reference.csv")
    s = s[s.stratum == "year_bin"]
    groups = ["<1.5 y", "1.5-2.5 y", ">=2.5 y"]
    fig, ax = plt.subplots(figsize=(MAX_W, 100 * MM))
    ax.axhspan(-0.1, 0.1, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color="#000000", lw=0.6, zorder=1)
    offs = np.linspace(-0.3, 0.3, len(KEY))
    for (m, col, mk, ls), o in zip(KEY, offs):
        d = s[s.method == m].set_index("group").reindex(groups)
        ax.errorbar(np.arange(3) + o, d["diff"], yerr=[d["diff"] - d.lo95, d.hi95 - d["diff"]], color=col, marker=mk, ls="none",
                    ms=3.5, lw=0.9, capsize=1.2, mfc="white" if m in OPEN else col, mew=0.8, label=LABEL[m], zorder=3)
    n = s[s.method == KEY[0][0]].set_index("group").reindex(groups).n
    lab = {"<1.5 y": "<1.5 years", "1.5-2.5 y": "1.5–2.5 years", ">=2.5 y": "≥2.5 years"}
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{lab[g]}\n(n = {int(v):,})" for g, v in zip(groups, n)])
    ax.set_xlabel("Time from last input test to target test")
    ax.set_ylabel("Difference in MAE from\nmean + population drift (dB)")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), columnspacing=1.2)
    fig.tight_layout()
    save(fig, out, f"{prefix}3")


# 3 誌とも同じ仕様（線画 1200 dpi、Arial 8 pt、幅 174 mm）。違うのはファイル名だけ
# bjo：別ファイル（TIFF/EPS）、cer：別ファイル（TIFF/EPS）、io：本文に埋め込み、ファイル名は Fig1.eps の形
JOURNALS = {"bjo": "Figure", "cer": "Figure", "io": "Fig"}
# 誌ごとの手法名の変更（BJO は本文の用語 tests にそろえる）
LABEL_J = {"bjo": {"Mean": "Mean of past tests"}}

if __name__ == "__main__":
    BASE = dict(LABEL)
    for j in (sys.argv[1:] or JOURNALS):
        LABEL.clear()
        LABEL.update(BASE, **LABEL_J.get(j, {}))
        for f in (fig_all_methods, fig_by_k, fig_by_years):
            f(Path("plan1/figures") / j, JOURNALS[j])
