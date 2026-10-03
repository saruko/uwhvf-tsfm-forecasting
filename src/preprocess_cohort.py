"""
UWHVF データセットから解析用コホートを抽出し、時系列予測用データセットを生成する。
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    csv_path = Path("plan1/data/uwhvf_repo/CSV/VF_Data.csv")
    out_dir = Path("plan1/data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print(f"Error: {csv_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)

    # 盲点 (LocID 26, 35) を除外した52箇所の感度カラム名
    blind_spots = {26, 35}
    valid_sens_cols = [f"Sens_{i}" for i in range(1, 55) if i not in blind_spots]
    print(f"Number of valid test locations: {len(valid_sens_cols)}")

    # 各眼の識別子 (PatID_Eye)
    df["EyeID"] = df["PatID"].astype(str) + "_" + df["Eye"].astype(str)

    # 時系列ソート
    df = df.sort_values(by=["EyeID", "FieldN"]).reset_index(drop=True)

    # 1眼あたりの検査数を集計
    eye_counts = df.groupby("EyeID").size()

    # k=3 (過去3回で第4回を予測), k=4 (第5回予測), k=5 (第6回予測)
    # skip=1 は学習効果の感度分析用：第1回検査を捨て、第2回から数える
    configs = [
        {"k_history": k, "target_idx": k, "min_tests": k + 1, "skip": skip}
        for skip in (0, 1)
        for k in (3, 4, 5)
    ]

    summary_records = []

    for cfg in configs:
        k = cfg["k_history"]
        tgt = cfg["target_idx"]
        min_n = cfg["min_tests"]
        skip = cfg["skip"]
        suffix = f"_skip{skip}" if skip else ""

        eligible_eyes = eye_counts[eye_counts >= min_n + skip].index
        sub_df = df[df["EyeID"].isin(eligible_eyes)].copy()

        # 各眼の最初の min_n + skip 検査を抽出
        sub_df = sub_df.groupby("EyeID").head(min_n + skip).reset_index(drop=True)

        samples = []
        for eye_id, group in sub_df.groupby("EyeID"):
            records = group.to_dict("records")[skip:]
            hist = records[:k]
            target = records[tgt]

            # 過去k回の感度行列 (k, 52)
            hist_sens = np.array([[r[col] for col in valid_sens_cols] for r in hist], dtype=np.float32)
            # 過去k回の経過時間 (k,)
            hist_times = np.array([r["Time_from_Baseline"] for r in hist], dtype=np.float32)
            # 過去k回のMTD (k,)
            hist_mtd = np.array([r["MTD"] for r in hist], dtype=np.float32)

            # ターゲット検査の感度 (52,)
            target_sens = np.array([target[col] for col in valid_sens_cols], dtype=np.float32)
            target_time = float(target["Time_from_Baseline"])
            target_mtd = float(target["MTD"])

            # 最終入力からの予測間隔 (年)
            lead_time = target_time - hist_times[-1]

            # ベースラインMTDによる重症度分類
            base_mtd = hist_mtd[0]
            if base_mtd >= -6.0:
                severity = "early"
            elif base_mtd >= -12.0:
                severity = "moderate"
            else:
                severity = "advanced"

            samples.append({
                "EyeID": eye_id,
                "PatID": hist[0]["PatID"],
                "Eye": hist[0]["Eye"],
                "Gender": hist[0].get("Gender", "Unknown"),
                "BaseAge": hist[0]["Age"],
                "BaseMTD": base_mtd,
                "Severity": severity,
                "LeadTime": lead_time,
                "HistSens": hist_sens,
                "HistTimes": hist_times,
                "HistMTD": hist_mtd,
                "TargetSens": target_sens,
                "TargetTime": target_time,
                "TargetMTD": target_mtd,
            })

        out_file = out_dir / f"cohort_k{k}{suffix}.npz"
        # npzとして保存
        np.savez_compressed(
            out_file,
            EyeID=np.array([s["EyeID"] for s in samples]),
            PatID=np.array([s["PatID"] for s in samples]),
            Eye=np.array([s["Eye"] for s in samples]),
            Severity=np.array([s["Severity"] for s in samples]),
            LeadTime=np.array([s["LeadTime"] for s in samples], dtype=np.float32),
            BaseMTD=np.array([s["BaseMTD"] for s in samples], dtype=np.float32),
            HistSens=np.stack([s["HistSens"] for s in samples]),
            HistTimes=np.stack([s["HistTimes"] for s in samples]),
            HistMTD=np.stack([s["HistMTD"] for s in samples]),
            TargetSens=np.stack([s["TargetSens"] for s in samples]),
            TargetMTD=np.array([s["TargetMTD"] for s in samples], dtype=np.float32),
        )
        print(f"Saved {out_file} (N = {len(samples)} eyes)")

        # サマリー集計
        lead_times = [s["LeadTime"] for s in samples]
        summary_records.append({
            "Cohort": f"k{k}{suffix}",
            "HistoryLength_k": k,
            "SkipFirst": skip,
            "TargetFieldN": tgt + 1 + skip,
            "NumEyes": len(samples),
            "NumPatients": len(set(s["PatID"] for s in samples)),
            "MedianLeadTime_yr": float(np.median(lead_times)),
            "IQR_LeadTime_yr": f"{np.percentile(lead_times, 25):.2f}-{np.percentile(lead_times, 75):.2f}",
            "Early_n": sum(1 for s in samples if s["Severity"] == "early"),
            "Moderate_n": sum(1 for s in samples if s["Severity"] == "moderate"),
            "Advanced_n": sum(1 for s in samples if s["Severity"] == "advanced"),
        })

    summary_df = pd.DataFrame(summary_records)
    summary_csv = out_dir / "cohort_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print("\n--- Cohort Summary ---")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
