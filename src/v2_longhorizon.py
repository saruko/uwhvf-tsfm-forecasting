"""
事後解析：長期予測（暦時間で 2〜3 年先・4〜5 年先）。目標の選択と、学習しない手法・MeanDrift・混合モデルの予測。
設計は analysis_plan_v2.md の「逸脱の記録」を参照。

実行：PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_longhorizon.py
出力：plan1/data/processed/v2/longhorizon/samples_k{k}.npz, meta_k{k}.csv, preds/k{k}__{method}.npy（形 (N, 52)）
"""
import numpy as np
import pandas as pd

import v2_data as D
import v2_classical as C
from v2_lh_common import OUT, STEP, WINDOWS, KS, select_target


def build(eyes, folds, k):
    """k ごとの評価行（眼 × 窓）。入力は最初の k 回、目標は窓の中心に最も近い 1 回。"""
    rows = []
    for window, (lo, hi) in WINDOWS.items():
        for eid, e in eyes.items():
            if len(e["times"]) < k + 1:
                continue
            j = select_target(e["times"], k, lo, hi)
            if j is not None:
                rows.append((window, eid, e, j))
    n = len(rows)
    hist = np.zeros((n, k, 52), np.float32); ht = np.zeros((n, k)); tgt = np.zeros((n, 52), np.float32)
    tt = np.zeros(n); tidx = np.zeros(n, int); meta = []
    for i, (window, eid, e, j) in enumerate(rows):
        hist[i], ht[i], tgt[i], tt[i], tidx[i] = e["sens"][:k], e["times"][:k], e["sens"][j], e["times"][j], j
        meta.append(dict(window=window, EyeID=eid, PatID=e["pat"], fold=folds[e["pat"]], base_mtd=float(e["mtd"][0]),
                         severity=D.severity(e["mtd"][0]), lead=float(tt[i] - ht[i, -1]),
                         step_A=int(j - (k - 1)), pos_B=float((tt[i] - ht[i, -1]) / STEP),
                         span_in=float(ht[i, -1] - ht[i, 0])))
    return hist, ht, tgt, tt, tidx, pd.DataFrame(meta)


def classical(hist, ht, tt, tidx, fold, drift, mixed):
    """(N, 52) の予測を手法ごとに返す。tt：目標の時刻、tidx：目標の検査番号（0 始まり）"""
    n, k, _ = hist.shape
    out = {"Mean": hist.mean(1), "MeanLast2": hist[:, -2:].mean(1), "LOCF": hist[:, -1]}
    lvl = hist[:, 0].copy()
    for j in range(1, k):
        lvl = 0.5 * hist[:, j] + 0.5 * lvl
    out["SES_a0.5"] = lvl
    b, tm, ym, _, _ = C.ols(ht, hist)
    out["PLR"] = ym + b * (tt[:, None] - tm)
    bi, im, yi, _, _ = C.ols(np.tile(np.arange(k, dtype=np.float64), (n, 1)), hist)
    out["PLR_index"] = yi + bi * (tidx[:, None] - im)
    md, mx = np.zeros_like(out["Mean"]), np.zeros_like(out["Mean"])
    for f in range(D.N_FOLDS):
        ix = fold == f
        md[ix] = hist[ix].mean(1) + drift[f][None] * (tt[ix, None] - ht[ix].mean(1, keepdims=True))
        mx[ix] = C.predict_mixed(hist[ix], ht[ix], tt[ix, None], *mixed[f])[:, 0]
    out["MeanDrift"], out["Mixed"] = md, mx
    return {m: C.clip(p) for m, p in out.items()}


def main():
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    train_ids = {f: [eid for eid, e in eyes.items() if folds[e["pat"]] != f] for f in range(D.N_FOLDS)}
    for f in range(D.N_FOLDS):
        D.assert_disjoint(eyes, train_ids[f], folds, f)
    drift = {f: C.fit_drift(eyes, train_ids[f]) for f in range(D.N_FOLDS)}
    mixed = {f: C.fit_mixed(eyes, train_ids[f]) for f in range(D.N_FOLDS)}
    for k in KS:
        hist, ht, tgt, tt, tidx, meta = build(eyes, folds, k)
        np.savez_compressed(OUT / f"samples_k{k}.npz", hist=hist, ht=ht, tgt=tgt, tt=tt, tidx=tidx)
        meta.to_csv(OUT / f"meta_k{k}.csv", index=False)
        preds = classical(hist, ht, tt, tidx, meta.fold.to_numpy(), drift, mixed)
        for m, p in preds.items():
            np.save(OUT / "preds" / f"k{k}__{m}.npy", p)
        print(f"\nk={k}: " + ", ".join(f"{w} {int((meta.window == w).sum())} eyes ({meta[meta.window == w].PatID.nunique()} pts)" for w in WINDOWS))
        print("  step_A (visits ahead) by window:\n" + meta.groupby("window").step_A.describe()[["min", "50%", "max"]].to_string())
        print("  pos_B (0.5-y steps) max:", meta.pos_B.max().round(2), "; input span <0.5 y (B not possible):", int((meta.span_in < STEP).sum()))
        for w in WINDOWS:
            ix = (meta.window == w).to_numpy()
            print(f"  MAE {w}: " + " ".join(f"{m}={np.abs(p[ix] - tgt[ix]).mean():.3f}" for m, p in preds.items()))


if __name__ == "__main__":
    main()
