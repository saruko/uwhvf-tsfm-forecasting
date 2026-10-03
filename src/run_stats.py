"""
全モデルの統計解析（plan1/data/processed/preds/ にある予測をすべて読む）

- 主な比較：各基盤モデル vs 「過去値の平均」（Mean）。差 = 基盤モデル − Mean（負なら基盤モデルが良い）
- 95%信頼区間：患者単位ブートストラップ（2,000回）
- p値：患者ごとに平均した差に対する Wilcoxon 符号順位検定（両眼の相関を避ける）。
  主要コホート（k3, k4, k5）の全比較に Holm 補正をかける
- 層別：ベースライン重症度、予測期間
- 副次：平均感度（52点の平均）の誤差、予測区間に実測値が入る割合
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PROCESSED = Path("plan1/data/processed")
OUT = Path("plan1/results")
COHORTS = ["k3", "k4", "k5", "k3_skip1", "k4_skip1", "k5_skip1"]
PRIMARY = ["k3", "k4", "k5"]
BASELINES = ["LOCF", "Mean", "MeanLast2", "SES_a0.5", "PLR", "ShrunkPLR"]
REFERENCE = "Mean"
LEAD_BINS = [0.0, 0.5, 1.0, 1.5, 2.0, np.inf]
LEAD_LABELS = ["<0.5", "0.5-1", "1-1.5", "1.5-2", ">=2"]


def load_cohort(cohort):
    data = np.load(PROCESSED / f"cohort_{cohort}.npz")
    preds = {}
    for f in sorted((PROCESSED / "preds").glob(f"{cohort}__*.npy")):
        name = f.stem.split("__", 1)[1]
        if not name.endswith("__q"):
            preds[name] = np.load(f)
    quants = {f.stem.split("__")[1]: np.load(f)
              for f in sorted((PROCESSED / "preds").glob(f"{cohort}__*__q.npy"))}
    return data, preds, quants


def patient_bootstrap_ci(diff, pat_ids, n_boot=2000, seed=42):
    """眼ごとの差 diff を患者単位で再標本化し、眼平均の差の95%CIを返す"""
    codes, pat_idx = np.unique(pat_ids, return_inverse=True)
    sums = np.bincount(pat_idx, weights=diff)
    counts = np.bincount(pat_idx).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(boot, [2.5, 97.5])


def patient_wilcoxon(diff, pat_ids):
    per_patient = pd.Series(diff).groupby(np.asarray(pat_ids)).mean().values
    if np.allclose(per_patient, 0):  # 予測が完全に一致（例：縮めた PLR が平均と同じになる場合）
        return 1.0
    return stats.wilcoxon(per_patient).pvalue


def model_kind(name):
    return "baseline" if name in BASELINES else "foundation"


def main():
    OUT.mkdir(exist_ok=True)
    overall, comps, strata, coverage = [], [], [], []

    for cohort in COHORTS:
        data, preds, quants = load_cohort(cohort)
        y = data["TargetSens"]
        pat = data["PatID"]
        sev = data["Severity"]
        lead_bin = pd.cut(data["LeadTime"], LEAD_BINS, right=False, labels=LEAD_LABELS).astype(str)
        k = data["HistSens"].shape[1]

        eye_mae = {m: np.abs(p - y).mean(axis=1) for m, p in preds.items()}
        ms_err = {m: np.abs(p.mean(axis=1) - y.mean(axis=1)) for m, p in preds.items()}

        for m in preds:
            overall.append({
                "cohort": cohort, "k": k, "N_eyes": len(y), "N_patients": len(np.unique(pat)),
                "model": m, "kind": model_kind(m),
                "MAE": eye_mae[m].mean(),
                "RMSE": np.sqrt(((preds[m] - y) ** 2).mean(axis=1)).mean(),
                "MS_AE": ms_err[m].mean(),
            })
            for col, groups in (("severity", sev), ("lead_time", lead_bin)):
                for g in np.unique(groups):
                    mask = groups == g
                    strata.append({"cohort": cohort, "model": m, "stratum": col, "group": g,
                                   "n_eyes": int(mask.sum()), "MAE": eye_mae[m][mask].mean(),
                                   "MAE_minus_Mean": (eye_mae[m] - eye_mae[REFERENCE])[mask].mean()})

        for m in preds:
            if m == REFERENCE:
                continue
            diff = eye_mae[m] - eye_mae[REFERENCE]
            lo, hi = patient_bootstrap_ci(diff, pat)
            lo2, hi2 = patient_bootstrap_ci(diff, pat, seed=43)
            comps.append({"cohort": cohort, "model": m, "kind": model_kind(m), "reference": REFERENCE,
                          "diff_MAE": diff.mean(), "CI_low": lo, "CI_high": hi,
                          "CI_shift_seed43": max(abs(lo - lo2), abs(hi - hi2)),
                          "p_patient_wilcoxon": patient_wilcoxon(diff, pat)})

        for m, q in quants.items():
            coverage.append({"cohort": cohort, "model": m,
                             "cover_80": ((y >= q[..., 0]) & (y <= q[..., 8])).mean(),
                             "cover_40": ((y >= q[..., 2]) & (y <= q[..., 6])).mean()})

    comps = pd.DataFrame(comps)
    prim = comps["cohort"].isin(PRIMARY)
    comps["p_holm"] = np.nan
    comps.loc[prim, "p_holm"] = multipletests(comps.loc[prim, "p_patient_wilcoxon"], method="holm")[1]

    pd.DataFrame(overall).to_csv(OUT / "overall_mae.csv", index=False)
    comps.to_csv(OUT / "comparisons_vs_mean.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "strata_mae.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "interval_coverage.csv", index=False)

    pd.set_option("display.width", 200)
    table = pd.DataFrame(overall).pivot(index="model", columns="cohort", values="MAE")[COHORTS]
    print("=== MAE (dB) ===")
    print(table.sort_values("k3").round(3).to_string())
    print("\n=== 基盤モデル − Mean（主要コホート）===")
    show = comps[prim & (comps["kind"] == "foundation")]
    print(show[["cohort", "model", "diff_MAE", "CI_low", "CI_high", "p_holm"]].round(4).to_string(index=False))
    print(f"\nシード変更による CI 端点の最大変化: {comps['CI_shift_seed43'].max():.4f} dB")


if __name__ == "__main__":
    main()
