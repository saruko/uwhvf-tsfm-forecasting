"""
Chronos-Bolt によるゼロショット視野感度予測スクリプト (k=3, 4, 5 一括実行)
"""
import sys
# 視野予測に不要なtorchvisionのABI不整合エラーを回避
sys.modules['torchvision'] = None

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from chronos import ChronosBoltPipeline

def run_chronos_for_cohort(npz_path, pipeline, batch_size=2048):
    data = np.load(npz_path)
    hist_sens = data["HistSens"]      # (N, k, 52)
    target_sens = data["TargetSens"]  # (N, 52)
    severity = data["Severity"]       # (N,)
    eye_id = data["EyeID"]           # (N,)
    pat_id = data["PatID"]           # (N,)
    lead_time = data["LeadTime"]     # (N,)

    N, k, n_points = hist_sens.shape
    print(f"\n--- Cohort k={k} (N={N} eyes, {N*n_points} time-series) ---")

    # (N, k, 52) -> (N * 52, k)
    all_series = hist_sens.transpose(0, 2, 1).reshape(-1, k)
    total_series = all_series.shape[0]

    preds = []
    # 推論ループ
    with torch.no_grad():
        for start_idx in range(0, total_series, batch_size):
            end_idx = min(start_idx + batch_size, total_series)
            batch = torch.tensor(all_series[start_idx:end_idx], dtype=torch.float32)
            # prediction_length = 1
            # forecast shape: (batch_size, 9, 1), 9 quantiles: [0.1, ..., 0.5(idx 4), ..., 0.9]
            forecast = pipeline.predict(batch, prediction_length=1)
            # 0.5分位点 (中央値) を点予測とする
            median_pred = forecast[:, 4, 0].cpu().numpy()
            preds.append(median_pred)

    all_preds = np.concatenate(preds, axis=0) # (N*52,)
    pred_sens = all_preds.reshape(N, n_points) # (N, 52)

    # 物理的制約クリッピング (0 - 40 dB)
    pred_sens_clipped = np.clip(pred_sens, 0.0, 40.0)

    # 評価指標
    abs_err = np.abs(target_sens - pred_sens_clipped)
    eye_mae = np.mean(abs_err, axis=1) # (N,)
    eye_rmse = np.sqrt(np.mean((target_sens - pred_sens_clipped) ** 2, axis=1))

    mean_mae = float(np.mean(eye_mae))
    std_mae = float(np.std(eye_mae))
    mean_rmse = float(np.mean(eye_rmse))

    print(f"Results: MAE = {mean_mae:.3f} +/- {std_mae:.3f} dB | RMSE = {mean_rmse:.3f} dB")
    for sev in ["early", "moderate", "advanced"]:
        mask = (severity == sev)
        if np.any(mask):
            print(f"  [{sev.capitalize()} (n={np.sum(mask)})] MAE = {np.mean(eye_mae[mask]):.3f} dB")

    # 各眼のレコードDataFrame
    res_df = pd.DataFrame({
        "EyeID": eye_id,
        "PatID": pat_id,
        "Severity": severity,
        "LeadTime": lead_time,
        "Chronos_MAE": eye_mae,
        "Chronos_RMSE": eye_rmse,
    })

    return {
        "k": k,
        "N": N,
        "MAE": mean_mae,
        "RMSE": mean_rmse,
        "predictions": pred_sens_clipped,
        "eval_df": res_df,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="amazon/chronos-bolt-tiny")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Loading pipeline: {args.model} on {args.device}...")
    pipeline = ChronosBoltPipeline.from_pretrained(
        args.model,
        device_map=args.device,
        torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
    )

    processed_dir = Path("plan1/data/processed")
    all_summary = []

    for k in [3, 4, 5]:
        npz_file = processed_dir / f"cohort_k{k}.npz"
        if not npz_file.exists():
            print(f"Warning: {npz_file} not found, skipping.")
            continue

        res = run_chronos_for_cohort(npz_file, pipeline, batch_size=args.batch_size)
        all_summary.append({
            "model": args.model,
            "k": k,
            "N": res["N"],
            "MAE": res["MAE"],
            "RMSE": res["RMSE"],
        })

        # 各眼の予測結果を保存
        out_eval = processed_dir / f"chronos_eval_k{k}.csv"
        res["eval_df"].to_csv(out_eval, index=False)
        # 予測行列も保存
        np.save(processed_dir / f"chronos_preds_k{k}.npy", res["predictions"])

    summary_df = pd.DataFrame(all_summary)
    summary_path = processed_dir / "chronos_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print("\n=== Chronos Zero-Shot Summary ===")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()
