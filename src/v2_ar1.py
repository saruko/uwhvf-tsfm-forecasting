"""
事後解析（analysis_plan_v2.md の逸脱の記録、2026-11-14 の (i)）：Naderi ら（Int Ophthalmol 2026;46:343）の点ごとの AR(1)。
眼ごと・測定点ごとに、最初の k 回を時間で直線に当て、その残差に平均のない AR(1) を最尤法で当てる。
予測 = 直線の目標時刻での値 + φ^h × 最後の残差。記述的、多重性の調整なし。

実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/src/v2_ar1.py
出力：data/processed/v2/preds_posthoc/k*__AR1-time.npy、k*__AR1-index.npy、
      results/v2/posthoc_ar1.csv（比較）、posthoc_ar1_phi.csv（φ の分布）
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, boot

PRED_POSTHOC = D.OUT / "preds_posthoc"
GRID = np.arange(-999, 1000) / 1000.0
SES, CFT = "SES_a0.5", "chronos2-multi-ft"


def detrend(t, y):
    """t: (n, k)、y: (n, k, L)。各系列の最小二乗の直線と残差。返り値：傾き b (n, L)、時間の平均 tm (n, 1)、平均 ym (n, L)、残差 W (n, k, L)"""
    tm = t.mean(1, keepdims=True)
    dt = t - tm
    sxx = np.maximum((dt ** 2).sum(1, keepdims=True), 1e-12)
    ym = y.mean(1)
    b = (dt[:, :, None] * (y - ym[:, None, :])).sum(1) / sxx
    W = y - (ym[:, None, :] + b[:, None, :] * dt[:, :, None])
    return b, tm, ym, W


def phi_mle(W, chunk=20000):
    """W: (m, k)。平均のない定常 AR(1) の厳密な尤度（σ² は最尤推定量で置換）を、φ の格子で最大化する。
    残差がすべて 0 の系列は φ = 0 とする"""
    m, k = W.shape
    w1 = W[:, 0] ** 2
    A = (W[:, 1:] ** 2).sum(1)
    B = (W[:, 1:] * W[:, :-1]).sum(1)
    C = (W[:, :-1] ** 2).sum(1)
    phi = np.zeros(m)
    lg = 0.5 * np.log(1 - GRID ** 2)
    for s in range(0, m, chunk):
        sl = slice(s, s + chunk)
        S = (w1[sl] + A[sl])[:, None] + (GRID ** 2)[None] * (C[sl] - w1[sl])[:, None] - 2 * GRID[None] * B[sl][:, None]
        S = np.maximum(S, 1e-300)
        ll = -0.5 * k * np.log(S / k) + lg[None]
        phi[sl] = GRID[np.argmax(ll, 1)]
    flat = (w1 + A) < 1e-12
    phi[flat] = 0.0
    return phi


def ar1_forecast(t, y, t_target):
    """t: (n, k)、y: (n, k, L)、t_target: (n, H)。返り値：予測 (n, H, L)、φ (n, L)"""
    n, k, L = y.shape
    b, tm, ym, W = detrend(t, y)
    phi = phi_mle(W.transpose(0, 2, 1).reshape(n * L, k)).reshape(n, L)
    H = t_target.shape[1]
    hs = np.arange(1, H + 1)
    trend = ym[:, None, :] + b[:, None, :] * (t_target - tm)[:, :, None]
    return trend + (phi[:, None, :] ** hs[None, :, None]) * W[:, -1, :][:, None, :], phi


def fit_all():
    PRED_POSTHOC.mkdir(exist_ok=True)
    rows = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz")
        hist, ht, tt = z["hist"].astype(np.float64), z["ht"], z["tt"]
        n = len(hist)
        tt_f = np.where(np.isnan(tt), ht[:, -1:] + np.arange(1, 4)[None], tt)  # 目標がない h の仮の時刻（評価には使わない）
        idx = np.tile(np.arange(k, dtype=np.float64), (n, 1))
        idx_t = np.tile(k - 1 + np.arange(1, 4, dtype=np.float64), (n, 1))
        for name, t, t_tg in (("AR1-time", ht, tt_f), ("AR1-index", idx, idx_t)):
            p, phi = ar1_forecast(t, hist, t_tg)
            p = np.clip(p, 0, 40).astype(np.float32)
            p[np.isnan(tt)] = np.nan
            np.save(PRED_POSTHOC / f"k{k}__{name}.npy", p)
            ok = ~np.isnan(tt[:, 0])
            rows.append(dict(k=k, version=name, n_series=phi.size, phi_median=float(np.median(phi)),
                             phi_q25=float(np.percentile(phi, 25)), phi_q75=float(np.percentile(phi, 75)),
                             boundary=float((np.abs(phi) >= 0.99).mean()), zero=float((phi == 0).mean()),
                             MAE_h1=float(np.abs(p[ok, 0] - z["tgt"][ok, 0]).mean())))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "posthoc_ar1_phi.csv", index=False)


def pred_path(m, k):
    p = PRED / f"k{k}__{m}.npy"
    return p if p.exists() else PRED_POSTHOC / f"k{k}__{m}.npy"


def load(methods, h):
    metas, err = [], {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, h - 1]); y = z["tgt"][ok, h - 1]
        mm = meta[ok].copy(); mm["k"] = k; metas.append(mm)
        for m in methods:
            p = np.load(pred_path(m, k))[ok, h - 1]
            assert not np.isnan(p).any(), (m, k, h)
            err[m].append(np.abs(p - y).mean(1))
    return pd.concat(metas, ignore_index=True), {m: np.concatenate(v) for m, v in err.items()}


def stats():
    pairs = [("AR1-time", REF), ("AR1-time", "PLR"), ("AR1-time", SES), ("AR1-time", CFT),
             ("AR1-index", REF), ("AR1-index", "PLR_index"), ("AR1-index", SES), ("AR1-index", CFT)]
    methods = sorted({m for p in pairs for m in p})
    rows = []
    for h in D.HS:
        meta, err = load(methods, h)
        groups = [("3-10 pooled", np.ones(len(meta), bool))] + ([(str(k), (meta.k == k).to_numpy()) for k in D.KS] if h == 1 else [])
        for kk, mask in groups:
            for a, b_ in pairs:
                r = boot(err[a][mask] - err[b_][mask], meta.PatID.to_numpy()[mask])
                rows.append(dict(h=h, k=kk, method=a, comparator=b_, MAE_method=err[a][mask].mean(),
                                 MAE_comparator=err[b_][mask].mean(), diff=r["diff"], lo95=r["lo95"], hi95=r["hi95"],
                                 n=r["n"], patients=r["patients"]))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_ar1.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[df.k == "3-10 pooled"].round(3).to_string(index=False))
    print(df[(df.h == 1) & (df.k != "3-10 pooled")].pivot(index="k", columns=["method", "comparator"], values="diff").round(3).to_string())


if __name__ == "__main__":
    fit_all()
    stats()
