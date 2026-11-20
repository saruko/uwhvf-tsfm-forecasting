"""
解析計画 v2 の 3.1〜3.3（GRU と追加学習を除く）：
学習しない手法、平均＋悪化補正（MeanDrift）、混合モデル（経験ベイズ）、リッジ回帰。
係数はすべて、評価用群を除いた学習用群から分割ごとに推定する。
基準（Mean か MeanDrift）の自動選択もここで行う（学習用の窓、k = 3〜10、h = 1 の MAE）。

出力：plan1/data/processed/v2/preds/k{k}__{method}.npy（形 (N, 3, 52)、目標がない h は NaN）
      plan1/results/v2/reference_selection.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import v2_data as D

PRED = D.OUT / "preds"
RES = Path("plan1/results/v2")
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]


def clip(p):
    return np.clip(p, 0.0, 40.0).astype(np.float32)


def ols(times, y):
    """times (n, k), y (n, k, 52) → 傾き (n,52)、時刻の平均 (n,1)、入力の平均 (n,52)、Sxx (n,1)、残差分散 (n,52)"""
    tm = times.mean(1, keepdims=True)
    ym = y.mean(1)
    dt = times - tm
    sxx = np.maximum((dt ** 2).sum(1, keepdims=True), 1e-9)
    b = (dt[:, :, None] * (y - ym[:, None, :])).sum(1) / sxx
    k = times.shape[1]
    resid = y - (ym[:, None, :] + b[:, None, :] * dt[:, :, None])
    s2 = (resid ** 2).sum(1) / max(k - 2, 1)
    return b, tm, ym, sxx, s2


def simple_methods(hist, ht, tt):
    """学習しない手法。返り値 {name: (N, 3, 52)}"""
    n, k, _ = hist.shape
    out = {}
    rep = lambda p: np.repeat(p[:, None, :], 3, axis=1)
    out["Mean"] = rep(hist.mean(1))
    out["MeanLast2"] = rep(hist[:, -2:].mean(1))
    lvl = hist[:, 0].copy()
    for j in range(1, k):
        lvl = 0.5 * hist[:, j] + 0.5 * lvl
    out["SES_a0.5"] = rep(lvl)
    out["LOCF"] = rep(hist[:, -1])
    b, tm, ym, _, _ = ols(ht, hist)
    out["PLR"] = ym[:, None, :] + b[:, None, :] * (tt - tm)[:, :, None]
    idx = np.tile(np.arange(k, dtype=np.float64), (n, 1))
    bi, im, yi, _, _ = ols(idx, hist)
    future_idx = (k - 1 + np.arange(1, 4))[None, :] - im
    out["PLR_index"] = yi[:, None, :] + bi[:, None, :] * future_idx[:, :, None]
    return out


def fit_drift(eyes, train_ids, first_only=False):
    """MeanDrift の d（52）：学習用の窓（全 k, h）での最小二乗"""
    num = np.zeros(52); den = 0.0
    for k in D.KS:
        for h in D.HS:
            X, T, Y, TY, _ = D.training_windows(eyes, train_ids, k, h, first_only)
            if len(X) == 0:
                continue
            dt = TY - T.mean(1)
            num += ((Y - X.mean(1)) * dt[:, None]).sum(0); den += (dt ** 2).sum()
    return num / den


def fit_mixed(eyes, train_ids):
    """混合モデルの μ、τ²、σ²（各 52）：学習用群の眼の全経過（5 回以上）の最小二乗の傾きから"""
    bs, se2, s2s, dfs = [], [], [], []
    for eid in train_ids:
        e = eyes[eid]
        if len(e["times"]) < 5:
            continue
        b, _, _, sxx, s2 = ols(e["times"][None], e["sens"][None])
        bs.append(b[0]); se2.append(s2[0] / sxx[0]); s2s.append(s2[0]); dfs.append(len(e["times"]) - 2)
    bs, se2, s2s, dfs = map(np.array, (bs, se2, s2s, dfs))
    mu = bs.mean(0)
    tau2 = np.maximum(bs.var(0) - se2.mean(0), 0.0)
    sigma2 = (s2s * dfs[:, None]).sum(0) / dfs.sum()
    return mu, tau2, sigma2


def predict_mixed(hist, ht, tt, mu, tau2, sigma2):
    b, tm, ym, sxx, _ = ols(ht, hist)
    w = tau2[None] / (tau2[None] + sigma2[None] / sxx)
    bstar = w * b + (1 - w) * mu[None]
    return ym[:, None, :] + bstar[:, None, :] * (tt - tm)[:, :, None]


def ridge_features(X, T, TY):
    gaps = np.diff(T, axis=1)
    return np.hstack([X.reshape(len(X), -1), gaps, (TY - T[:, -1])[:, None]])


def fit_ridge(eyes, train_ids, k, alphas=ALPHAS, first_only=False):
    Xs, Ys, Gs = [], [], []
    for h in D.HS:
        X, T, Y, TY, P = D.training_windows(eyes, train_ids, k, h, first_only)
        Xs.append(ridge_features(X, T, TY)); Ys.append(Y - X.mean(1)); Gs.append(P)
    X, Y, G = np.vstack(Xs), np.vstack(Ys), np.concatenate(Gs)
    gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": list(alphas)},
                      cv=GroupKFold(n_splits=3), scoring="neg_mean_absolute_error")
    gs.fit(X, Y, groups=G)
    return gs.best_estimator_, gs.best_params_["ridge__alpha"]


def main():
    PRED.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    train_ids = {f: [eid for eid, ff in eye_fold.items() if ff != f] for f in range(D.N_FOLDS)}
    for f in range(D.N_FOLDS):
        D.assert_disjoint(eyes, train_ids[f], folds, f)

    # 分割ごとに MeanDrift と混合モデルの係数を推定し、基準選択用の学習データの MAE を集計
    drift, mixed = {}, {}
    sel = {"Mean": 0.0, "MeanDrift": 0.0, "n": 0}
    for f in range(D.N_FOLDS):
        drift[f] = fit_drift(eyes, train_ids[f])
        mixed[f] = fit_mixed(eyes, train_ids[f])
        for k in D.KS:
            X, T, Y, TY, _ = D.training_windows(eyes, train_ids[f], k, 1)
            m = X.mean(1)
            md = clip(m + drift[f][None] * (TY - T.mean(1))[:, None])
            sel["Mean"] += np.abs(clip(m) - Y).mean(1).sum(); sel["MeanDrift"] += np.abs(md - Y).mean(1).sum(); sel["n"] += len(X)
        print(f"fold {f}: drift mean {drift[f].mean():+.3f} dB/yr, mixed mu mean {mixed[f][0].mean():+.3f}, "
              f"tau2 mean {mixed[f][1].mean():.3f}")
    ref = "MeanDrift" if sel["MeanDrift"] < sel["Mean"] else "Mean"
    json.dump({"reference": ref, "train_MAE_Mean": float(sel["Mean"] / sel["n"]), "train_MAE_MeanDrift": float(sel["MeanDrift"] / sel["n"]),
               "n_windows": sel["n"], "drift_per_fold_mean_dB_per_yr": {f: float(drift[f].mean()) for f in drift}},
              open(RES / "reference_selection.json", "w"), indent=2)
    print(f"Reference = {ref}  (train MAE Mean {sel['Mean']/sel['n']:.4f}, MeanDrift {sel['MeanDrift']/sel['n']:.4f})")

    alphas = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        hist, ht, tt = z["hist"], z["ht"], z["tt"]
        tt_f = np.where(np.isnan(tt), ht[:, -1:] + np.arange(1, 4)[None], tt)  # 目標がない h の仮の時刻（評価には使わない）
        preds = simple_methods(hist, ht, tt_f)
        preds["MeanDrift"] = np.zeros_like(preds["Mean"]); preds["Mixed"] = np.zeros_like(preds["Mean"]); preds["Ridge"] = np.zeros_like(preds["Mean"])
        for f in range(D.N_FOLDS):
            ix = (meta.fold == f).to_numpy()
            preds["MeanDrift"][ix] = hist[ix].mean(1)[:, None, :] + drift[f][None, None, :] * (tt_f[ix] - ht[ix].mean(1, keepdims=True))[:, :, None]
            preds["Mixed"][ix] = predict_mixed(hist[ix], ht[ix], tt_f[ix], *mixed[f])
            model, a = fit_ridge(eyes, train_ids[f], k)
            alphas.append(dict(k=k, fold=f, alpha=a))
            for h in D.HS:
                F = ridge_features(hist[ix], ht[ix], tt_f[ix, h - 1])
                preds["Ridge"][ix, h - 1] = hist[ix].mean(1) + model.predict(F)
        missing = np.isnan(tt)
        for name, p in preds.items():
            p = clip(p); p[missing] = np.nan
            np.save(PRED / f"k{k}__{name}.npy", p)
        y = z["tgt"][:, 0]
        print(f"k={k}: " + " ".join(f"{n}={np.abs(clip(p)[:, 0] - y).mean():.3f}" for n, p in preds.items()))
    pd.DataFrame(alphas).to_csv(RES / "ridge_alphas.csv", index=False)


if __name__ == "__main__":
    main()
