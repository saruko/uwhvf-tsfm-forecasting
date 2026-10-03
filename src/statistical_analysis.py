"""
統計解析スクリプト：患者単位ブートストラップによる95%信頼区間およびWilcoxon検定
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def patient_level_bootstrap(df, metric_col_a, metric_col_b, n_boot=2000, seed=42):
    """
    患者単位 (PatID) でリサンプリングし、差 (A - B) の95%信頼区間を計算する。
    """
    rng = np.random.default_rng(seed)
    unique_patients = df["PatID"].unique()
    n_pts = len(unique_patients)

    patient_groups = {pid: group for pid, group in df.groupby("PatID")}

    diffs = []
    for _ in range(n_boot):
        sample_pts = rng.choice(unique_patients, size=n_pts, replace=True)
        # 抽出された患者の全眼データを結合
        sample_dfs = [patient_groups[pid] for pid in sample_pts]
        boot_df = pd.concat(sample_dfs, axis=0)

        mean_a = boot_df[metric_col_a].mean()
        mean_b = boot_df[metric_col_b].mean()
        diffs.append(mean_a - mean_b)

    diffs = np.array(diffs)
    ci_lower = np.percentile(diffs, 2.5)
    ci_upper = np.percentile(diffs, 97.5)
    mean_diff = np.mean(diffs)

    return mean_diff, ci_lower, ci_upper

def compare_models(eval_df):
    """
    eval_df: columns = ['EyeID', 'PatID', 'Severity', 'LeadTime', 'LOCF_MAE', 'PLR_MAE', 'Chronos_MAE', ...]
    """
    print("\n--- 統計的比較 (vs PLR) ---")
    models = [c.replace("_MAE", "") for c in eval_df.columns if c.endswith("_MAE") and c != "PLR_MAE"]

    results = []
    for m in models:
        m_col = f"{m}_MAE"
        # 1. 全体差とブートストラップ95%CI
        mean_diff, ci_l, ci_u = patient_level_bootstrap(eval_df, m_col, "PLR_MAE")
        
        # 2. Wilcoxon符号順位検定
        w_stat, p_val = stats.wilcoxon(eval_df[m_col], eval_df["PLR_MAE"])

        print(f"[{m} vs PLR] Diff: {mean_diff:+.3f} dB (95% CI: [{ci_l:+.3f}, {ci_u:+.3f}]) | p = {p_val:.2e}")

        results.append({
            "Comparison": f"{m} vs PLR",
            "Mean_Diff_dB": mean_diff,
            "CI_95_Lower": ci_l,
            "CI_95_Upper": ci_u,
            "Wilcoxon_p": p_val,
        })

    res_df = pd.DataFrame(results)
    # Holm補正
    # p値のソートと補正
    res_df = res_df.sort_values("Wilcoxon_p").reset_index(drop=True)
    m_tests = len(res_df)
    res_df["Holm_p"] = [min(1.0, p * (m_tests - i)) for i, p in enumerate(res_df["Wilcoxon_p"])]

    return res_df

if __name__ == "__main__":
    print("Statistical analysis module loaded.")
