"""
探索的解析 (p)（analysis_plan_v2.md の逸脱の記録、2026-11-14 21:41）：目標（実測値）も 40 dB に丸めた MAE。保存済みの予測のみ。
1 回先・k = 3〜10 まとめ。主解析の 20 構成と追加学習した TimesFM 2.5 の 3 版で、MAE と、基準・指数平滑との差（もとの目標と丸めた目標）。
感度帯別（(m1) と同じ 8 層）の、基準・指数平滑・追加学習した Chronos-2 の測定点ごとの MAE と、40 dB を超える目標の割合。
出力：results/v2/posthoc_clip40.csv、posthoc_clip40_strata.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_clip40.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import boot, REF, RES

PRED = D.OUT / "preds"
METHODS = ["Mean", "MeanLast2", "SES_a0.5", "LOCF", "PLR", "PLR_index", "MeanDrift", "Mixed", "Ridge", "GRU", "chronos-bolt-tiny",
           "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time", "timesfm25-uni", "timesfm3-uni",
           "timesfm3-multi", "moirai2-small-uni", "chronos2-multi-ft", "timesfm25-uni-ft", "timesfm25-uni-ftlora", "timesfm25-uni-ft5"]
SENS_BINS = [-np.inf, 5, 10, 15, 20, 25, 30, 35, np.inf]
SENS_LABELS = ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", ">=35"]


def load():
    y, pat, sens, P = [], [], [], {m: [] for m in METHODS}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        y.append(z["tgt"][ok, 0]); pat.append(meta.PatID.to_numpy()[ok]); sens.append(z["hist"][ok].mean(1))
        for m in METHODS:
            P[m].append(np.load(PRED / f"k{k}__{m}.npy")[ok, 0])
    return np.concatenate(y), np.concatenate(pat), np.concatenate(sens), {m: np.concatenate(v) for m, v in P.items()}


def main():
    y, pat, sens, P = load()
    assert len(METHODS) == 23 and len(y) == 9281
    yc = np.minimum(y, 40)
    print(f"目標 > 40 dB：{(y > 40).mean() * 100:.3f}%（{int((y > 40).sum())} 点）、最大 {y.max():.2f} dB")
    rows = []
    for tgt, lab in ((y, "original"), (yc, "clipped40")):
        err = {m: np.abs(P[m] - tgt).mean(1) for m in METHODS}
        for m in METHODS:
            r = dict(target=lab, method=m, MAE=err[m].mean())
            for b in (REF, "SES_a0.5"):
                if m != b:
                    d = boot(err[m] - err[b], pat)
                    r.update({f"vs_{b}": d["diff"], f"vs_{b}_lo95": d["lo95"], f"vs_{b}_hi95": d["hi95"]})
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_clip40.csv", index=False)
    w = df.pivot(index="method", columns="target", values="MAE")
    w["change"] = w.clipped40 - w.original
    print(w.loc[METHODS].round(4).to_string())
    for b in (REF, "SES_a0.5"):
        x = df.pivot(index="method", columns="target", values=f"vs_{b}").dropna()
        print(f"差（対 {b}）の変化の最大：{(x.clipped40 - x.original).abs().max():.4f} dB")
    # 感度帯別
    st = pd.cut(sens.ravel(), SENS_BINS, labels=SENS_LABELS, right=False).astype(str)
    pl = np.repeat(pat, 52)
    srows = []
    for s in SENS_LABELS:
        m_ = st == s
        r = dict(stratum=s, n_locations=int(m_.sum()), pct_target_over40=(y.ravel()[m_] > 40).mean() * 100)
        for m in (REF, "SES_a0.5", "chronos2-multi-ft"):
            for tgt, lab in ((y, "original"), (yc, "clipped40")):
                r[f"MAE_{m}_{lab}"] = np.abs(P[m] - tgt).ravel()[m_].mean()
        e = {lab: np.abs(P["chronos2-multi-ft"] - tgt).ravel()[m_] - np.abs(P["SES_a0.5"] - tgt).ravel()[m_]
             for tgt, lab in ((y, "original"), (yc, "clipped40"))}
        for lab, d in e.items():
            b = boot(d, pl[m_])
            r.update({f"ft_vs_SES_{lab}": b["diff"], f"ft_vs_SES_{lab}_lo95": b["lo95"], f"ft_vs_SES_{lab}_hi95": b["hi95"]})
        srows.append(r)
    sd = pd.DataFrame(srows)
    sd.to_csv(RES / "posthoc_clip40_strata.csv", index=False)
    pd.set_option("display.width", 250)
    print(sd.round(3).to_string())


if __name__ == "__main__":
    main()
