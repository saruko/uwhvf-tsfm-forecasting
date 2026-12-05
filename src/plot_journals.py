"""
投稿先ごとの図（BJO など）。TVST 版の図（plot_v2.py、figures/v2/）は変更しない。

各誌の投稿規定に共通して合わせること：
  - グラフは線画扱い → ベクター（EPS、PDF）と 1200 dpi の TIFF を出す（PNG は原稿への埋め込みと確認用、300 dpi）
  - 文字は Arial、仕上がりで 8 pt 以上。幅は 174 mm 以下。線は 0.3 pt 以上
  - 図の中に題や説明文を入れない（凡例の記号の説明は可）。背景のグリッドは描かない
  - 色だけで区別しない（BJO の冊子は白黒）。記号の形と線種でも区別する
  - EPS は透明を扱えないので、塗りは不透明の薄い灰色にする

実行：plan1/.venv/Scripts/python.exe plan1/src/plot_journals.py [bjo]   （作業ディレクトリは research_protocol_ML）
"""
import json
import re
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
    "Mean": "Mean of past fields", "MeanDrift": "Mean + population drift", "MeanLast2": "Mean of last two tests",
    "SES_a0.5": "Exponential smoothing", "LOCF": "Last observation", "PLR": "PLR (test times)", "PLR_index": "PLR (test order)",
    "Mixed": "Mixed model", "Ridge": "Ridge regression", "GRU": "GRU",
    "chronos2-multi-ft": "Chronos-2, fine-tuned", "chronos2-multi": "Chronos-2, zero-shot, multivariate",
    "chronos2-multi-time": "Chronos-2, zero-shot, multivariate + test times", "chronos2-uni": "Chronos-2, zero-shot, univariate",
    "chronos-bolt-tiny": "Chronos-Bolt Tiny, zero-shot", "chronos-bolt-base": "Chronos-Bolt Base, zero-shot", "timesfm25-uni": "TimesFM 2.5, zero-shot",
    "timesfm3-uni": "TimesFM 3.0, zero-shot, univariate", "timesfm3-multi": "TimesFM 3.0, zero-shot, multivariate",
    "moirai2-small-uni": "Moirai 2.0 small, zero-shot",
    "timesfm25-uni-ft": "TimesFM 2.5, fine-tuned, full*", "timesfm25-uni-ftlora": "TimesFM 2.5, fine-tuned, LoRA*",
}
# 手法ごとの色・記号・線種（Okabe-Ito）。図 1〜3 で同じ手法は同じ記号にする（2026-10-17 改定：以前は図 1 だけ手法の種類で色分けしていた）。
# 白黒でも記号の形と塗りで区別できる。図 1 のその他の手法は、小さい灰色の塗りつぶし円で描く
KEY = [("Mean", "#000000", "h", (0, (4, 2))), ("SES_a0.5", "#E69F00", "s", (0, (4, 2))), ("Mixed", "#009E73", "^", "-"),
       ("Ridge", "#0072B2", "v", "-"), ("GRU", "#56B4E9", "P", "-"), ("chronos2-multi-ft", "#D55E00", "D", "-"),
       ("chronos2-multi", "#CC79A7", "X", (0, (1, 1.5))), ("timesfm25-uni", "#666666", "o", (0, (1, 1.5)))]
OPEN = {"timesfm25-uni"}  # 白抜きの記号
OTHER = dict(marker="o", ms=2.5, color="#9E9E9E")  # 図 1 の、図 2・3 にない手法
MS, CAP, LW, MEW = 4, 1.5, 0.9, 0.8  # 記号の大きさ、誤差線の端、線幅、記号の縁（3 図共通）


def num(v):
    """数の書き方は本文（BMJ 式）にそろえる：4 桁は区切らず、5 桁以上は空白で区切る"""
    v = int(v)
    return f"{v:,}".replace(",", " ") if v >= 10000 else str(v)


def ref_label():
    """軸の名前に使う基準の名前（文中なので先頭を小文字にする）"""
    return LABEL["MeanDrift"][0].lower() + LABEL["MeanDrift"][1:]


TITLE_CASE = False  # Ophthalmology Glaucoma は軸の名前を Title Case にする（規定の作図規則）
MINOR = {"a", "an", "the", "and", "or", "for", "in", "of", "from", "to", "by", "with", "on", "at", "vs"}


def axlab(s):
    """軸の名前。TITLE_CASE のとき、最初と最後の語と主要な語を大文字にする（ハイフンの後も。単位と k はそのまま）"""
    if not TITLE_CASE:
        return s
    words = list(re.finditer(r"[A-Za-z][A-Za-z-]*", s))

    def cap(i, m):
        w = m.group(0)
        if len(w) == 1 or w.isupper() or w == "dB":  # k、MAE、dB はそのまま
            return w
        if 0 < i < len(words) - 1 and w.lower() in MINOR:
            return w.lower()
        return "-".join(x[:1].upper() + x[1:] for x in w.split("-"))
    out, last = [], 0
    for i, m in enumerate(words):
        out += [s[last:m.start()], cap(i, m)]
        last = m.end()
    return "".join(out) + s[last:]


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.eps", format="eps")
    fig.savefig(out / f"{name}.pdf")
    if RGB_PNG:
        fig.savefig(out / f"{name}_pngtmp.png", dpi=300, facecolor="white")
        Image.open(out / f"{name}_pngtmp.png").convert("RGB").save(out / f"{name}.png", dpi=(300, 300))
        (out / f"{name}_pngtmp.png").unlink()
    else:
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
    for tag in (() if NO_FT256 else ("timesfm_ft",)) + ("timesfm_ftlora",) + (("timesfm_ft5",) if WITH_FT5 else ()):
        r = pd.read_csv(RES / f"posthoc_{tag}.csv")
        r = r[(r.k == "3-10 pooled") & (r.h == 1) & (r.comparator == REF)].iloc[0]
        extra.append(dict(method="timesfm25-uni-" + tag.split("_")[1], diff=r["diff"], lo95=r.lo95, hi95=r.hi95))
    a = pd.concat([a, pd.DataFrame(extra)], ignore_index=True).sort_values("diff", ascending=False).reset_index(drop=True)
    sep = None
    if GROUPED:   # TVST v14：探索的に追加学習した TimesFM 2.5 を下にまとめ、横線で区切る
        ex = a.method.str.startswith("timesfm25-uni-ft")
        a = pd.concat([a[ex], a[~ex]], ignore_index=True)   # 行 0 が図の下端
        sep = ex.sum() - 0.5
    fig, ax = plt.subplots(figsize=(MAX_W, 120 * MM))
    if sep is not None:
        ax.axhline(sep, color="#000000", lw=0.6, zorder=1)
    ax.axvspan(-0.1, 0.1, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color="#000000", lw=0.6, zorder=1)
    style = {m: (col, mk) for m, col, mk, _ in KEY}
    for yi, r in a.iterrows():
        if r.method in style:
            col, mk = style[r.method]
            kw = dict(fmt=mk, ms=MS, mfc="white" if r.method in OPEN else col, mec=col, ecolor=col)
        else:
            kw = dict(fmt=OTHER["marker"], ms=OTHER["ms"], mfc=OTHER["color"], mec=OTHER["color"], ecolor=OTHER["color"])
        ax.errorbar(r["diff"], yi, xerr=[[r["diff"] - r.lo95], [r.hi95 - r["diff"]]], elinewidth=LW, capsize=CAP, mew=MEW,
                    zorder=3, **kw)
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels([LABEL[m] for m in a.method])
    ax.set_ylim(-0.7, len(a) - 0.3)
    ax.set_xlabel(axlab(f"Difference in MAE from {ref_label()} (dB)"))
    fig.tight_layout()
    save(fig, out, f"{prefix}1")


def fig_by_k(out, prefix="Figure"):
    c = pd.read_csv(RES / "cells_k_h.csv")
    c = c[c.h == 1]
    fig, ax = plt.subplots(figsize=(MAX_W, (140 if FIG2_SPREAD else 115) * MM))
    ax.axhspan(-0.1, 0.1, color=BAND, lw=0, zorder=0)
    ax.axhline(0, color="#000000", lw=0.6, zorder=1)
    if KSEP:      # TVST v14：k の間に細い縦線（横にずらした点がどの k かを読みやすくする）
        for x in np.arange(3.5, 10.5):
            ax.axvline(x, color="#BBBBBB", lw=0.4, zorder=0.5)
    offs = np.linspace(-0.40, 0.40, len(KEY)) if FIG2_SPREAD else np.linspace(-0.36, 0.36, len(KEY))
    line_lw = 0.6 if FIG2_SPREAD else LW   # IO v18：k=3〜5 の重なりを減らすため、点を結ぶ線だけ細くする
    for (m, col, mk, ls), o in zip(KEY, offs):
        s = c[c.method == m].sort_values("k")
        ax.errorbar(s.k + o, s["diff"], yerr=[s["diff"] - s.lo95, s.hi95 - s["diff"]], color=col, marker=mk, ls=ls,
                    ms=MS, lw=line_lw, elinewidth=LW, capsize=CAP, mfc="white" if m in OPEN else col, mew=MEW, label=LABEL[m], zorder=3)
    n = c[c.method == KEY[0][0]].sort_values("k").n.to_numpy()
    ax.set_xticks(range(3, 11))
    ax.set_xticklabels([f"{k}\n(n = {num(v)})" for k, v in zip(range(3, 11), n)])
    ax.set_xlim(2.45, 10.55)
    ax.set_xlabel(axlab("Number of input tests (k)"))
    ax.set_ylabel(axlab(f"Difference in MAE from\n{ref_label()} (dB)"))
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.2)
    fig.tight_layout()
    save(fig, out, f"{prefix}2")


def fig_by_years(out, prefix="Figure"):
    if YEARS_H1:  # IO v18：1〜3 回先をまとめるとホライズンと交絡するため、1 回先の予測に限定した層別（事後解析）を描く
        s = pd.read_csv(RES / "posthoc_yearbin_h1.csv")
        s = s[s.kind == "vs_benchmark"].rename(columns={"year_bin": "group"})
    else:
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
                    ms=MS, lw=LW, elinewidth=LW, capsize=CAP, mfc="white" if m in OPEN else col, mew=MEW, label=LABEL[m], zorder=3)
    n = s[s.method == KEY[0][0]].set_index("group").reindex(groups).n
    lab = {"<1.5 y": "<1.5 years", "1.5-2.5 y": "1.5–2.5 years", ">=2.5 y": "≥2.5 years"}
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{lab[g]}\n(n = {num(v)})" for g, v in zip(groups, n)])
    ax.set_xlabel(axlab("Time from last input test to target test"))
    ax.set_ylabel(axlab(f"Difference in MAE from\n{ref_label()} (dB)"))
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), columnspacing=1.2)
    fig.tight_layout()
    save(fig, out, f"{prefix}3")


# 3 誌とも同じ仕様（線画 1200 dpi、Arial 8 pt、幅 174 mm）。違うのはファイル名だけ
# bjo：別ファイル（TIFF/EPS）、cer：別ファイル（TIFF/EPS）、io：本文に埋め込み、ファイル名は Fig1.eps の形
JOURNALS = {"bjo": "Figure", "cer": "Figure", "io": "Fig"}
# BJO v5（2026-10-17）：図 1〜3 で手法の記号を統一した版。既存の figures/bjo は残す
JOURNALS["bjo_v5"] = "Figure"
# 誌ごとの手法名の変更（BJO は本文の用語 tests にそろえる）
LABEL_J = {"bjo": {"Mean": "Mean of past tests"},
           # BJO v5：基準の名前を本文の drift-corrected mean にそろえ、事後の追加学習は * でなく (post hoc) で示す
           "bjo_v5": {"Mean": "Mean of past tests", "MeanDrift": "Drift-corrected mean",
                      "timesfm25-uni-ft": "TimesFM 2.5, fine-tuned, full (post hoc)",
                      "timesfm25-uni-ftlora": "TimesFM 2.5, fine-tuned, LoRA (post hoc)"}}
# Ophthalmology Glaucoma（2026-10-27）：BJO v5 の図の軸の名前を Title Case にした版。規定の Helvetica は Windows にないため Arial のまま
JOURNALS["og"] = "Figure"
LABEL_J["og"] = LABEL_J["bjo_v5"]
# Ophthalmology Glaucoma v3（2026-11-14）：図 1 に、1 ステップ 5 眼で追加学習した TimesFM 2.5（事後解析）を加える。
# 3 つの設定を 1 ステップの眼の数で区別する。図 2・3 は og と同じ
JOURNALS["og_v3"] = "Figure"
LABEL_J["og_v3"] = {**LABEL_J["og"], "timesfm25-uni-ft": "TimesFM 2.5, fine-tuned, full, 256 eyes/step (post hoc)",
                    "timesfm25-uni-ftlora": "TimesFM 2.5, fine-tuned, LoRA, 256 eyes/step (post hoc)",
                    "timesfm25-uni-ft5": "TimesFM 2.5, fine-tuned, full, 5 eyes/step (post hoc)"}
# TVST（2026-11-15）：og_v3 と同じ図で、本文の用語に合わせて事後解析の印を (post hoc) から (exploratory) にした版
JOURNALS["tvst"] = "Figure"
LABEL_J["tvst"] = {k: v.replace("(post hoc)", "(exploratory)") for k, v in LABEL_J["og_v3"].items()}
# TVST v14（2026-11-15）：図 1 で探索的な TimesFM 2.5 の 3 行を下にまとめて区切り、
# 図 2 で k の間に縦線を入れる。figures/tvst（v13 まで）は残す
JOURNALS["tvst_v14"] = "Figure"
LABEL_J["tvst_v14"] = LABEL_J["tvst"]
# TVST v18（2026-11-19、骨子の整理）：図 1 から 1 ステップ 256 眼の全層版 TimesFM 2.5 を外し、補足表 S8 にだけ載せる。
# 他は tvst_v14 と同じ。figures/tvst_v14 は残す
JOURNALS["tvst_v18"] = "Figure"
LABEL_J["tvst_v18"] = LABEL_J["tvst"]
# International Ophthalmology v14（2026-11-25、用語の統一）：tvst_v18 と同じ図で、手法名と軸の名前を本文の対訳表
# にそろえた版。figures/tvst_v18 は残す
JOURNALS["io_v14"] = "Figure"
LABEL_J["io_v14"] = {**LABEL_J["tvst_v18"], "Mean": "Historical mean", "MeanDrift": "Mean with drift",
                     "SES_a0.5": "Simple exponential smoothing", "LOCF": "Naïve forecast"}
# International Ophthalmology v17（2026-11-28）：io_v14 と同一データ・ラベルで、主要系列 timesfm25-uni の灰色を黒枠白抜きへ変更、PNG も RGB 化
JOURNALS["io_v17"] = "Fig"
LABEL_J["io_v17"] = LABEL_J["io_v14"]
# International Ophthalmology v18（2026-11-28）：io_v17 と同じ記号・ラベルで、図 3 を 1 回先の予測に限定した
# 目標までの時間別の層別（posthoc_yearbin_h1.csv）に差し替え、図 2 は縦を伸ばし点の横のずらしを広げる。figures/io_v17 は残す
JOURNALS["io_v18"] = "Fig"
LABEL_J["io_v18"] = LABEL_J["io_v14"]
V18_LIKE = ("tvst_v18", "io_v14", "io_v17", "io_v18")
WITH_FT5 = False
GROUPED = KSEP = False
NO_FT256 = False
RGB_PNG = False
YEARS_H1 = FIG2_SPREAD = False
BASE_KEY = list(KEY)

if __name__ == "__main__":
    BASE = dict(LABEL)
    for j in (sys.argv[1:] or [j for j in JOURNALS if j not in ("bjo_v5", "og", "og_v3", "tvst", "tvst_v14") + V18_LIKE]):
        LABEL.clear()
        LABEL.update(BASE, **LABEL_J.get(j, {}))
        KEY[:] = [
            (m, "#000000" if (j in ("io_v17", "io_v18") and m == "timesfm25-uni") else col, mk, ls)
            for m, col, mk, ls in BASE_KEY
        ]
        RGB_PNG = j in ("io_v17", "io_v18")
        YEARS_H1 = FIG2_SPREAD = j == "io_v18"
        TITLE_CASE = j in ("og", "og_v3", "tvst", "tvst_v14") + V18_LIKE
        WITH_FT5 = j in ("og_v3", "tvst", "tvst_v14") + V18_LIKE
        GROUPED = KSEP = j in ("tvst_v14",) + V18_LIKE
        NO_FT256 = j in V18_LIKE
        for f in (fig_all_methods, fig_by_k, fig_by_years):
            f(Path("plan1/figures") / j, JOURNALS[j])
