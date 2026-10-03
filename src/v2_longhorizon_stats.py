"""
事後解析：長期予測の集計（記述的。検定による判定・多重性の補正はしない）。設計は analysis_plan_v2.md の「逸脱の記録」。

(k, 窓) ごとに、各手法の MAE と、基準（MeanDrift、reference_selection.json）・Mean との MAE の差（患者単位ブートストラップの 95% / 90% CI）、
80% / 40% 予測区間の被覆率（基盤モデルのみ）を出す。方法 B は、格子を作れた眼だけで比較する（同じ眼で基準も再計算する）。
方法 B − 方法 A の差も、B が使えた眼で出す。

実行：PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_longhorizon_stats.py
出力：plan1/results/v2/longhorizon_mae.csv, longhorizon_B_vs_A.csv, longhorizon_cohorts.csv
"""
import numpy as np
import pandas as pd

from v2_stats import RES, REF, boot
from v2_lh_common import OUT, STEP, WINDOWS, KS

PRED = OUT / "preds"


def main():
    pd.set_option("display.width", 220)
    methods = sorted({p.stem.split("__")[1] for p in PRED.glob("k3__*.npy") if not p.stem.endswith("__q")})
    classical = [m for m in methods if not m.endswith(("_A", "_B"))]
    tsfm = [m for m in methods if m.endswith(("_A", "_B"))]
    rows, cohorts, bva = [], [], []
    for k in KS:
        z = np.load(OUT / f"samples_k{k}.npz"); meta = pd.read_csv(OUT / f"meta_k{k}.csv"); tgt = z["tgt"]
        P = {m: np.load(PRED / f"k{k}__{m}.npy") for m in methods}
        Q = {m: np.load(PRED / f"k{k}__{m}__q.npy") for m in tsfm}
        err = {m: np.abs(P[m] - tgt).mean(1) for m in methods}            # NaN = その方法で予測できなかった眼（B のみ）
        for w in WINDOWS:
            win = (meta.window == w).to_numpy()
            pat = meta.PatID.to_numpy()
            cohorts.append(dict(k=k, window=w, eyes=int(win.sum()), patients=int(meta.PatID[win].nunique()),
                                eyes_B_available=int((win & (meta.span_in >= STEP).to_numpy()).sum()),
                                median_lead_y=float(meta.lead[win].median()), reported=bool(win.sum() >= 200)))
            for m in methods:
                use = win & ~np.isnan(err[m])
                r = dict(k=k, window=w, method=m, n=int(use.sum()), patients=int(meta.PatID[use].nunique()), MAE=err[m][use].mean())
                for ref, tag in ((REF, "ref"), ("Mean", "mean")):
                    if m != ref:
                        b = boot(err[m][use] - err[ref][use], pat[use])      # 同じ眼で基準も比べる
                        r.update({f"diff_vs_{tag}": b["diff"], f"lo95_vs_{tag}": b["lo95"], f"hi95_vs_{tag}": b["hi95"],
                                  f"lo90_vs_{tag}": b["lo90"], f"hi90_vs_{tag}": b["hi90"], f"MAE_{tag}_same_eyes": err[ref][use].mean()})
                if m in Q:
                    y, q = tgt[use], Q[m][use]
                    r.update(cover_80=float(((y >= q[..., 0]) & (y <= q[..., 8])).mean()), cover_40=float(((y >= q[..., 2]) & (y <= q[..., 6])).mean()))
                rows.append(r)
            for m in tsfm:
                if m.endswith("_B"):
                    a = m[:-1] + "A"
                    use = win & ~np.isnan(err[m])
                    b = boot(err[m][use] - err[a][use], pat[use])
                    bva.append(dict(k=k, window=w, model=m[:-2], n=int(use.sum()), MAE_B=err[m][use].mean(), MAE_A=err[a][use].mean(),
                                    diff_B_minus_A=b["diff"], lo95=b["lo95"], hi95=b["hi95"]))
    df = pd.DataFrame(rows); df.to_csv(RES / "longhorizon_mae.csv", index=False)
    pd.DataFrame(bva).to_csv(RES / "longhorizon_B_vs_A.csv", index=False)
    pd.DataFrame(cohorts).to_csv(RES / "longhorizon_cohorts.csv", index=False)

    print(f"基準 = {REF}\n\n=== コホート ===\n{pd.DataFrame(cohorts).to_string(index=False)}")
    for w in WINDOWS:
        sub = df[(df.k == 5) & (df.window == w)].sort_values("MAE")
        print(f"\n=== k = 5, {w}: MAE と {REF} との差（95% CI）===")
        print(sub[["method", "n", "MAE", "diff_vs_ref", "lo95_vs_ref", "hi95_vs_ref", "diff_vs_mean", "cover_80"]].round(3).to_string(index=False))
    print("\n=== 方法 B − 方法 A（k = 5）===")
    print(pd.DataFrame(bva).query("k == 5").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
