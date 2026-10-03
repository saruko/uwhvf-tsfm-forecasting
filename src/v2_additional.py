"""
査読対応の事後解析 (a)(b)(c)（analysis_plan_v2.md の 2026-10-03 の項）。
(a) k の重みをそろえた MAE  (b) 同等性マージンの感度  (c) 時間情報をそろえた比較（MeanDrift・混合・リッジ。GRU は v2_additional_gru.py）

実行：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_additional.py（先に v2_additional_gru.py を実行しておく）
出力：plan1/results/v2/addl_macro_k.csv, addl_margin_sensitivity.csv, addl_equal_input.csv
      plan1/data/processed/v2/preds_blind/k{k}__{MeanDriftIdx,MixedIdx,RidgeIdx}.npy, blind_reference.json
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
import v2_classical as C
import v2_stats as S

RES = Path("plan1/results/v2")
BLIND = D.OUT / "preds_blind"
MARGINS = (0.1, 0.25, 0.5)


# ---------------------------------------------------------------- 共通：予測の誤差を (k, h=1) ごとに読む
def load_err_h1(spec):
    """spec: {名前: 予測を置いたディレクトリ}。返り値：{k: (meta, {名前: サンプル MAE})}（h = 1）"""
    out = {}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        errs = {m: np.abs(np.load(d / f"k{k}__{m}.npy")[ok, 0] - z["tgt"][ok, 0]).mean(1) for m, d in spec.items()}
        out[k] = (meta[ok].reset_index(drop=True), errs)
    return out


def boot_macro(diffs, pats, seed=D.SEED):
    """k ごとの差（配列）を、患者単位の再抽出のもとで k に等しい重みをつけて平均する。diffs, pats: {k: array}"""
    codes = np.unique(np.concatenate(list(pats.values())))
    P = len(codes)
    s, c = {}, {}
    for k in diffs:
        idx = np.searchsorted(codes, pats[k])
        s[k] = np.bincount(idx, weights=diffs[k], minlength=P); c[k] = np.bincount(idx, minlength=P).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, P, size=(S.N_BOOT, P))
    b = np.mean([s[k][draws].sum(1) / np.maximum(c[k][draws].sum(1), 1) for k in diffs], axis=0)
    return dict(diff=float(np.mean([diffs[k].mean() for k in diffs])), lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5),
                lo90=np.percentile(b, 5), hi90=np.percentile(b, 95))


def macro_mae(errs, m):
    return float(np.mean([errs[k][1][m].mean() for k in errs]))


# ---------------------------------------------------------------- (a)
def part_a(methods, spec):
    errs = load_err_h1(spec)
    rows = []
    for m in methods:
        if m != S.REF:
            r = boot_macro({k: errs[k][1][m] - errs[k][1][S.REF] for k in errs}, {k: errs[k][0].PatID.to_numpy() for k in errs})
            r.update(method=m, comparator=S.REF, MAE_macro=macro_mae(errs, m), MAE_comparator_macro=macro_mae(errs, S.REF)); rows.append(r)
    for a, b in (("chronos2-multi-ft", "SES_a0.5"), ("timesfm25-uni-ftlora", "SES_a0.5"), ("chronos2-multi-ft", "timesfm25-uni-ftlora"),
                 ("timesfm25-uni-ft", "timesfm25-uni"), ("timesfm25-uni-ftlora", "timesfm25-uni"), ("chronos2-multi-ft", "chronos2-multi"),
                 ("timesfm25-uni", "SES_a0.5"), ("chronos2-multi", "SES_a0.5")):
        r = boot_macro({k: errs[k][1][a] - errs[k][1][b] for k in errs}, {k: errs[k][0].PatID.to_numpy() for k in errs})
        r.update(method=a, comparator=b, MAE_macro=macro_mae(errs, a), MAE_comparator_macro=macro_mae(errs, b)); rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "addl_macro_k.csv", index=False)
    return df


# ---------------------------------------------------------------- (b)
def classify(r, m):
    if r.lo90 > -m and r.hi90 < m:
        return "equivalent"
    if r.hi95 < -m:
        return "better_beyond_margin"
    if r.lo95 > m:
        return "worse_beyond_margin"
    return "inconclusive"


def part_b():
    allm = pd.read_csv(RES / "all_methods_h1_vs_reference.csv")
    allm["comparator"] = allm["reference"]
    allm =allm[["method", "comparator", "diff", "lo95", "hi95", "lo90", "hi90"]]
    rows = []
    for _, r in allm.iterrows():
        row = r.to_dict()
        for m in MARGINS:
            row[f"class_{m}"] = classify(r, m)
        rows.append(row)
    df = pd.DataFrame(rows)
    zs =["chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time",
          "timesfm25-uni", "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni"]
    summ = []
    for m in MARGINS:
        sub = df[df.method.isin(zs)]
        summ.append(dict(margin=m, zero_shot_better_beyond_margin=int((sub[f"class_{m}"] == "better_beyond_margin").sum()),
                         zero_shot_equivalent=int((sub[f"class_{m}"] == "equivalent").sum()),
                         zero_shot_worse_beyond_margin=int((sub[f"class_{m}"] == "worse_beyond_margin").sum()),
                         zero_shot_inconclusive=int((sub[f"class_{m}"] == "inconclusive").sum()), n_zero_shot=len(sub)))
    df.to_csv(RES / "addl_margin_sensitivity.csv", index=False)
    pd.DataFrame(summ).to_csv(RES / "addl_margin_zero_shot_summary.csv", index=False)
    return df, pd.DataFrame(summ)


# ---------------------------------------------------------------- (c) 時間情報を検査番号と先行き回数 h に置き換えた版
def idx_target_offset(k, h):
    """MeanDriftIdx の目標：入力の検査番号の平均 (k-1)/2 から目標の検査番号 k-1+h までの距離"""
    return h + (k - 1) / 2.0


def fit_drift_idx(eyes, train_ids):
    num = np.zeros(52); den = 0.0
    for k in D.KS:
        for h in D.HS:
            X, T, Y, TY, _ = D.training_windows(eyes, train_ids, k, h)
            if len(X) == 0:
                continue
            dt = idx_target_offset(k, h)
            num += ((Y - X.mean(1)) * dt).sum(0); den += len(X) * dt ** 2
    return num / den


def fit_mixed_idx(eyes, train_ids):
    bs, se2, s2s, dfs = [], [], [], []
    for eid in train_ids:
        e = eyes[eid]; n = len(e["times"])
        if n < 5:
            continue
        b, _, _, sxx, s2 = C.ols(np.arange(n, dtype=np.float64)[None], e["sens"][None])
        bs.append(b[0]); se2.append(s2[0] / sxx[0]); s2s.append(s2[0]); dfs.append(n - 2)
    bs, se2, s2s, dfs = map(np.array, (bs, se2, s2s, dfs))
    mu = bs.mean(0); tau2 = np.maximum(bs.var(0) - se2.mean(0), 0.0)
    sigma2 = (s2s * dfs[:, None]).sum(0) / dfs.sum()
    return mu, tau2, sigma2


def ridge_features_idx(X, h):
    return np.hstack([X.reshape(len(X), -1), np.full((len(X), 1), float(h))])


def fit_ridge_idx(eyes, train_ids, k):
    Xs, Ys, Gs = [], [], []
    for h in D.HS:
        X, T, Y, TY, P = D.training_windows(eyes, train_ids, k, h)
        Xs.append(ridge_features_idx(X, h)); Ys.append(Y - X.mean(1)); Gs.append(P)
    X, Y, G = np.vstack(Xs), np.vstack(Ys), np.concatenate(Gs)
    gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": list(C.ALPHAS)},
                      cv=GroupKFold(n_splits=3), scoring="neg_mean_absolute_error")
    gs.fit(X, Y, groups=G)
    return gs.best_estimator_


def part_c_fit():
    BLIND.mkdir(parents=True, exist_ok=True)
    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    train_ids = {f: [eid for eid, ff in eye_fold.items() if ff != f] for f in range(D.N_FOLDS)}
    drift, mixed = {}, {}
    sel = {"Mean": 0.0, "MeanDriftIdx": 0.0, "n": 0}
    for f in range(D.N_FOLDS):
        D.assert_disjoint(eyes, train_ids[f], folds, f)
        drift[f] = fit_drift_idx(eyes, train_ids[f]); mixed[f] = fit_mixed_idx(eyes, train_ids[f])
        for k in D.KS:
            X, T, Y, TY, _ = D.training_windows(eyes, train_ids[f], k, 1)
            m = X.mean(1)
            sel["Mean"] += np.abs(C.clip(m) - Y).mean(1).sum()
            sel["MeanDriftIdx"] += np.abs(C.clip(m + drift[f][None] * idx_target_offset(k, 1)) - Y).mean(1).sum(); sel["n"] += len(X)
    ref = "MeanDriftIdx" if sel["MeanDriftIdx"] < sel["Mean"] else "Mean"
    json.dump({"reference_blind": ref, "train_MAE_Mean": float(sel["Mean"] / sel["n"]), "train_MAE_MeanDriftIdx": float(sel["MeanDriftIdx"] / sel["n"])},
              open(BLIND / "blind_reference.json", "w"), indent=2)
    print("blind reference:", ref, sel["Mean"] / sel["n"], sel["MeanDriftIdx"] / sel["n"])
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        hist = z["hist"]; n = len(hist)
        preds = {m: np.zeros((n, 3, 52), np.float32) for m in ("MeanDriftIdx", "MixedIdx", "RidgeIdx")}
        offs = np.array([idx_target_offset(k, h) for h in D.HS])
        # 混合モデル：入力の検査番号 0..k-1、目標の番号 k-1+h
        t_in = np.tile(np.arange(k, dtype=np.float64), (n, 1)); t_tg = np.tile(k - 1 + np.arange(1, 4, dtype=np.float64), (n, 1))
        for f in range(D.N_FOLDS):
            ix = (meta.fold == f).to_numpy()
            preds["MeanDriftIdx"][ix] = hist[ix].mean(1)[:, None, :] + drift[f][None, None, :] * offs[None, :, None]
            preds["MixedIdx"][ix] = C.predict_mixed(hist[ix], t_in[ix], t_tg[ix], *mixed[f])
            model = fit_ridge_idx(eyes, train_ids[f], k)
            for h in D.HS:
                preds["RidgeIdx"][ix, h - 1] = hist[ix].mean(1) + model.predict(ridge_features_idx(hist[ix], h))
        missing = np.isnan(z["tt"])
        for m, p in preds.items():
            p = C.clip(p); p[missing] = np.nan
            np.save(BLIND / f"k{k}__{m}.npy", p)
        y = z["tgt"][:, 0]
        print(f"k={k}: " + " ".join(f"{m}={np.nanmean(np.abs(np.load(BLIND / f'k{k}__{m}.npy')[:, 0] - y)):.3f}" for m in preds), flush=True)
    return ref


def part_c_stats():
    """時間を使わない入力にそろえた比較。基準は blind_reference.json の方。"""
    ref = json.load(open(BLIND / "blind_reference.json"))["reference_blind"]
    assert all((BLIND / f"k{k}__GRUIdx.npy").exists() for k in D.KS), "GRUIdx の予測がない（先に v2_additional_gru.py を実行する）"
    blind =[m for m in ("MeanDriftIdx", "MixedIdx", "RidgeIdx", "GRUIdx") if (BLIND / f"k3__{m}.npy").exists()]
    spec = {m: BLIND for m in blind}
    base = ["Mean", "MeanLast2", "SES_a0.5", "LOCF", "PLR_index", "chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi",
            "timesfm25-uni", "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni", "chronos2-multi-ft", "timesfm25-uni-ft", "timesfm25-uni-ftlora"]
    spec.update({m: C.PRED for m in base})
    # 比較の相手（時間つきの元の版）も並べる
    time_aware = ["MeanDrift", "Mixed", "Ridge", "GRU", "PLR", "chronos2-multi-time"]
    spec.update({m: C.PRED for m in time_aware})
    spec = {m: d for m, d in spec.items() if all((d / f"k{k}__{m}.npy").exists() for k in D.KS)}
    meta_all, errs = [], {m: [] for m in spec}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0]); meta_all.append(meta[ok])
        for m, d in spec.items():
            errs[m].append(np.abs(np.load(d / f"k{k}__{m}.npy")[ok, 0] - z["tgt"][ok, 0]).mean(1))
    meta = pd.concat(meta_all, ignore_index=True); err = {m: np.concatenate(v) for m, v in errs.items()}
    mask = np.ones(len(meta), bool)
    ref_name = "MeanDriftIdx" if ref == "MeanDriftIdx" else "Mean"
    rows = []
    for m in err:
        if m == ref_name:
            continue
        r = S.compare(err, meta, mask, m, ref_name); r["comparator_kind"] = "blind_reference"; rows.append(r)
    for m in ("MeanDriftIdx", "MixedIdx", "RidgeIdx", "GRUIdx", "SES_a0.5"):
        if m in err:
            r = S.compare(err, meta, mask, "chronos2-multi-ft", m); rows.append(dict(r, comparator_kind="ft_vs_blind"))
    # 時間つきの元の版との差（情報を外した影響）
    for blind_m, orig in (("MeanDriftIdx", "MeanDrift"), ("MixedIdx", "Mixed"), ("RidgeIdx", "Ridge"), ("GRUIdx", "GRU")):
        if blind_m in err and orig in err:
            r = S.compare(err, meta, mask, blind_m, orig); rows.append(dict(r, comparator_kind="blind_minus_timeaware"))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "addl_equal_input.csv", index=False)
    return df, ref_name


def main():
    methods = S.methods_available()
    spec = {m: C.PRED for m in methods}
    a = part_a(methods, spec)
    pd.set_option("display.width", 220)
    print("=== (a) macro-k vs reference ===")
    print(a[["method", "comparator", "MAE_macro", "MAE_comparator_macro", "diff", "lo95", "hi95"]].round(3).to_string(index=False))
    df, summ = part_b()
    print("\n=== (b) zero-shot classification by margin ===\n", summ.to_string(index=False))
    part_c_fit()
    c, ref_name = part_c_stats()
    print("\n=== (c) blind reference:", ref_name, "===")
    print(c[["method", "reference", "MAE_method", "MAE_reference", "diff", "lo95", "hi95", "comparator_kind"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
