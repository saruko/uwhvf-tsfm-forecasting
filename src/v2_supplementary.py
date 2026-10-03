"""
追加解析（解析計画 v2 には含まれない）
1. 予測区間の幅（mean interval width）を報告
2. Population drift (d_ℓ) の分布を報告
3. Ridge回帰のグリッド拡大（100000 追加）
（Method × k の交互作用は v2_posthoc.py の同時ブートストラップに統合。ここでは扱わない）

出力：plan1/results/v2/supp_*.csv
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("plan1/src")))
import v2_data as D

PRED = D.OUT / "preds"
RES = Path("plan1/results/v2")
REF = json.load(open(RES / "reference_selection.json"))["reference"]


def interval_width():
    """予測区間の幅（80%: q90-q10, 40%: q70-q30）をモデル・h別に算出"""
    methods = sorted(p.stem.split("__")[1].replace("__q", "") for p in PRED.glob("k3__*__q.npy"))
    rows = []
    for m in methods:
        for h in D.HS:
            w80_sum, w40_sum, n = 0.0, 0.0, 0
            for k in D.KS:
                z = np.load(D.OUT / f"samples_k{k}.npz")
                try:
                    q = np.load(PRED / f"k{k}__{m}__q.npy")
                except ValueError:
                    print(f"  [warn] could not load k{k}__{m}__q.npy, skipping")
                    continue
                ok = ~np.isnan(z["tt"][:, h - 1])
                qq = q[ok, h - 1]  # (n, 52, 9)
                w80_sum += (qq[..., 8] - qq[..., 0]).sum()
                w40_sum += (qq[..., 6] - qq[..., 2]).sum()
                n += qq.shape[0] * 52
            if n > 0:
                rows.append(dict(method=m, h=h, width_80=w80_sum / n, width_40=w40_sum / n))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "supp_interval_width.csv", index=False)
    print("=== Interval width ===")
    print(df.to_string(index=False))
    return df


def population_drift():
    """Population drift d_ℓ の分布を全5 fold で算出し、中央値・IQR・範囲を報告"""
    import v2_classical as C
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    all_d = []
    for f in range(D.N_FOLDS):
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        d = C.fit_drift(eyes, train_ids)
        all_d.append(d)
    all_d = np.stack(all_d)  # (5, 52)
    # fold-averaged drift per location
    d_mean = all_d.mean(0)  # (52,)
    summary = dict(
        median=np.median(d_mean),
        q25=np.percentile(d_mean, 25),
        q75=np.percentile(d_mean, 75),
        min=d_mean.min(),
        max=d_mean.max(),
        mean=d_mean.mean(),
        std=d_mean.std(),
        n_negative=int((d_mean < 0).sum()),
        n_locations=len(d_mean),
    )
    pd.DataFrame([summary]).to_csv(RES / "supp_drift_summary.csv", index=False)
    pd.DataFrame({"location": range(52), "drift_dB_per_year": d_mean}).to_csv(
        RES / "supp_drift_by_location.csv", index=False
    )
    print("\n=== Population drift (dB/year, averaged across folds) ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    return summary


def ridge_expanded_grid():
    """Ridge回帰のグリッドを {0.1, ..., 10000, 100000} に拡大して再実行"""
    import v2_classical as C
    ALPHAS_EXPANDED = C.ALPHAS + [100000]

    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}

    preds = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    alphas_new = []

    for f in range(D.N_FOLDS):
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        for k in D.KS:
            model, alpha = C.fit_ridge(eyes, train_ids, k, alphas=ALPHAS_EXPANDED)
            alphas_new.append(dict(k=k, fold=f, alpha=alpha))

            # predict
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            hist, ht, tt = z["hist"][ix], z["ht"][ix], z["tt"][ix]
            for h in D.HS:
                ok = ~np.isnan(tt[:, h - 1])
                if not ok.any():
                    continue
                feat = C.ridge_features(hist[ok], ht[ok], tt[ok, h - 1])
                r = model.predict(feat)
                out = preds[k][ix]
                out[ok, h - 1] = np.clip(hist[ok].mean(1) + r, 0, 40)
                preds[k][ix] = out
        print(f"  Ridge expanded: fold {f} done")

    alphas_df = pd.DataFrame(alphas_new)
    alphas_df.to_csv(RES / "supp_ridge_alphas_expanded.csv", index=False)

    # Save predictions and compute MAE comparison
    for k in D.KS:
        np.save(PRED / f"k{k}__Ridge_expanded.npy", preds[k])

    # Compare MAE with original Ridge
    rows = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz")
        orig = np.load(PRED / f"k{k}__Ridge.npy")
        new = preds[k]
        for h in D.HS:
            ok = ~np.isnan(z["tt"][:, h - 1])
            mae_orig = np.abs(orig[ok, h - 1] - z["tgt"][ok, h - 1]).mean()
            mae_new = np.abs(new[ok, h - 1] - z["tgt"][ok, h - 1]).mean()
            rows.append(dict(k=k, h=h, mae_original=mae_orig, mae_expanded=mae_new, diff=mae_new - mae_orig))
    comp = pd.DataFrame(rows)
    comp.to_csv(RES / "supp_ridge_comparison.csv", index=False)

    print("\n=== Ridge expanded grid alphas ===")
    print(alphas_df.pivot(index="k", columns="fold", values="alpha").to_string())
    print(f"\nAt upper bound (100000): {(alphas_df.alpha == 100000).sum()} / {len(alphas_df)}")
    print("\n=== Ridge MAE comparison (h=1, pooled) ===")
    h1 = comp[comp.h == 1]
    print(f"  Original mean: {h1.mae_original.mean():.4f}, Expanded mean: {h1.mae_expanded.mean():.4f}, Diff: {h1['diff'].mean():.4f}")
    return alphas_df, comp


if __name__ == "__main__":
    print("=== Layer 2 additional analyses ===\n")
    interval_width()
    try:
        population_drift()
    except ImportError as e:
        print(f"\n[Skip] Population drift ({e})")
    # Ridge expanded grid is computationally intensive, run separately if needed
    if "--ridge" in sys.argv:
        ridge_expanded_grid()
    else:
        print("\n[Skip] Ridge expanded grid (use --ridge to run)")
