"""
事後解析 (m)（analysis_plan_v2.md の逸脱の記録、2026-11-14 12:59）：感度帯別・進行速度別の誤差。保存済みの予測（1 回先、k = 3〜10 まとめ）だけを使う。
(m1) 測定点の入力の平均感度の 8 層で、測定点ごとの MAE。ブートストラップは測定点の誤差を患者ごとに集計（v2_stats.boot）。
(m2) 眼の進行速度の 3 層で、52 点の MAE と平均の偏り（予測 − 実測）。傾きは、その眼のすべての検査から予測の目標の検査を除き、
     MTD を検査時刻に最小二乗で当てたもの（主）。参考として、入力の k 回だけの傾きでも層に分ける。
出力：results/v2/posthoc_strata_sensitivity.csv、posthoc_strata_progression.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_strata.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import boot, REF, RES

PRED, PRED_POSTHOC = D.OUT / "preds", D.OUT / "preds_posthoc"
METHODS = ["MeanDrift", "SES_a0.5", "Mixed", "Ridge", "GRU", "GRU-tuned", "wen-cascadenet5", "chronos2-multi-ft", "chronos2-multi",
           "timesfm25-uni", "PLR"]
SENS_BINS = [-np.inf, 5, 10, 15, 20, 25, 30, 35, np.inf]
SENS_LABELS = ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", ">=35"]
SLOPE_BINS = [-np.inf, -1.0, -0.5, np.inf]
SLOPE_LABELS = ["< -1.0", "-1.0 to < -0.5", ">= -0.5"]


def pred_path(m, k):
    p = PRED / f"k{k}__{m}.npy"
    return p if p.exists() else PRED_POSTHOC / f"k{k}__{m}.npy"


def ols_slope(t, y):
    t = t - t.mean()
    return float((t * (y - y.mean())).sum() / (t * t).sum()) if (t * t).sum() > 0 else np.nan


def load():
    eyes = D.load_eyes()
    methods = [m for m in METHODS if pred_path(m, 3).exists()]
    rows, loc = [], {m: [] for m in methods}
    loc_sens, loc_pat, y_all, p_all = [], [], [], {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        y, hist, mm = z["tgt"][ok, 0], z["hist"][ok], meta[ok].reset_index(drop=True)
        for i, r in mm.iterrows():
            e = eyes[r.EyeID]
            keep = np.ones(len(e["times"]), bool); keep[k] = False          # 目標の検査（0 始まりで k 番目）を除く
            rows.append(dict(k=k, EyeID=r.EyeID, PatID=r.PatID, n_tests=len(e["times"]),
                             slope_excl_target=ols_slope(e["times"][keep], e["mtd"][keep]),
                             slope_input=ols_slope(e["times"][:k], e["mtd"][:k]),
                             interval=float(z["tt"][ok][i, 0] - z["ht"][ok][i, -1])))
        loc_sens.append(hist.mean(1).ravel()); loc_pat.append(np.repeat(mm.PatID.to_numpy(), 52))
        y_all.append(y)
        for m in methods:
            p = np.load(pred_path(m, k))[ok, 0]
            assert not np.isnan(p).any(), (m, k)
            p_all[m].append(p)
    fc = pd.DataFrame(rows)
    y = np.concatenate(y_all)
    P = {m: np.concatenate(v) for m, v in p_all.items()}
    return methods, fc, y, P, np.concatenate(loc_sens), np.concatenate(loc_pat)


def comparisons(methods):
    out = [(m, REF) for m in methods if m != REF]
    if "chronos2-multi-ft" in methods:
        out.append(("chronos2-multi-ft", "SES_a0.5"))
    return out


def m1(methods, y, P, sens, pat):
    stratum = pd.cut(sens, SENS_BINS, labels=SENS_LABELS, right=False).astype(str)
    err = {m: np.abs(P[m] - y).ravel() for m in methods}
    rows = []
    for s in SENS_LABELS:
        mask = stratum == s
        base = dict(stratum=s, n_locations=int(mask.sum()), n_patients=len(np.unique(pat[mask])))
        for m in methods:
            rows.append(dict(**base, kind="MAE", method=m, comparator="", value=err[m][mask].mean()))
        for a, b in comparisons(methods):
            r = boot(err[a][mask] - err[b][mask], pat[mask])
            rows.append(dict(**base, kind="difference", method=a, comparator=b, value=r["diff"], lo95=r["lo95"], hi95=r["hi95"]))
    return pd.DataFrame(rows)


def m2(methods, fc, y, P):
    err = {m: np.abs(P[m] - y).mean(1) for m in methods}
    bias = {m: (P[m] - y).mean(1) for m in methods}
    pat = fc.PatID.to_numpy()
    rows = []
    for version in ("slope_excl_target", "slope_input"):
        stratum = pd.cut(fc[version], SLOPE_BINS, labels=SLOPE_LABELS, right=False).astype(str).to_numpy()
        for s in SLOPE_LABELS:
            mask = stratum == s
            base = dict(version=version, stratum=s, n_forecasts=int(mask.sum()), n_eyes=fc.EyeID[mask].nunique(),
                        n_patients=len(np.unique(pat[mask])), mean_slope=fc[version][mask].mean(),
                        mean_interval=fc.interval[mask].mean())
            for m in methods:
                r = boot(bias[m][mask], pat[mask])
                rows.append(dict(**base, kind="MAE", method=m, comparator="", value=err[m][mask].mean()))
                rows.append(dict(**base, kind="bias", method=m, comparator="", value=r["diff"], lo95=r["lo95"], hi95=r["hi95"]))
            for a, b in comparisons(methods):
                r = boot(err[a][mask] - err[b][mask], pat[mask])
                rows.append(dict(**base, kind="difference", method=a, comparator=b, value=r["diff"], lo95=r["lo95"], hi95=r["hi95"]))
    return pd.DataFrame(rows)


def main():
    methods, fc, y, P, sens, pat = load()
    print("methods:", methods, "forecasts:", len(fc), "locations:", len(sens))
    assert len(fc) == 9281 and len(sens) == 9281 * 52
    a = m1(methods, y, P, sens, pat); a.to_csv(RES / "posthoc_strata_sensitivity.csv", index=False)
    b = m2(methods, fc, y, P); b.to_csv(RES / "posthoc_strata_progression.csv", index=False)
    pd.set_option("display.width", 250)
    for df, key in ((a, "stratum"), (b[b.version == "slope_excl_target"], "stratum")):
        print(df[df.kind == "MAE"].pivot_table(index="method", columns=key, values="value").round(2).to_string())
        d = df[(df.kind == "difference")].copy()
        d["txt"] = d.apply(lambda r: f"{r.value:+.2f} ({r.lo95:+.2f},{r.hi95:+.2f})", axis=1)
        print(d.pivot_table(index=["method", "comparator"], columns=key, values="txt", aggfunc="first").to_string())
    bb = b[(b.kind == "bias") & (b.method.isin(["SES_a0.5", "MeanDrift", "chronos2-multi-ft"]))]
    print(bb[["version", "stratum", "n_eyes", "n_forecasts", "mean_slope", "mean_interval", "method", "value", "lo95", "hi95"]].round(3).to_string())


if __name__ == "__main__":
    main()
