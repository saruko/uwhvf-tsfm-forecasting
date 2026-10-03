"""
ベースラインモデルの実装：LOCF（前回値保持）および PLR（測定点別線形回帰）
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

def run_locf(hist_sens):
    """
    LOCF (Last Observation Carried Forward)
    Input: (N, k, 52)
    Output: (N, 52)
    """
    return hist_sens[:, -1, :].copy()

def run_plr(hist_sens, hist_times, target_time, clip=True):
    """
    PLR (Pointwise Linear Regression)
    Input:
      hist_sens: (N, k, 52)
      hist_times: (N, k)
      target_time: (N,) またはスカラー
    Output:
      pred_sens: (N, 52)
    """
    N, k, n_points = hist_sens.shape
    pred = np.zeros((N, n_points), dtype=np.float32)

    # 各眼の線形回帰
    for i in range(N):
        t = hist_times[i]  # (k,)
        # 傾きと切片をベクトル演算 (52点一括)
        # y: (k, 52)
        y = hist_sens[i]
        
        t_mean = np.mean(t)
        y_mean = np.mean(y, axis=0) # (52,)

        t_diff = t - t_mean # (k,)
        denom = np.sum(t_diff ** 2)

        if denom < 1e-6:
            # 時間差がゼロまたは極小の場合は平均値
            pred[i] = y_mean
        else:
            # slope: sum(t_diff * (y - y_mean)) / denom -> (52,)
            slope = np.sum(t_diff[:, None] * (y - y_mean), axis=0) / denom
            intercept = y_mean - slope * t_mean
            t_tgt = target_time[i] if isinstance(target_time, (np.ndarray, list)) else target_time
            pred[i] = intercept + slope * t_tgt

    if clip:
        pred = np.clip(pred, 0.0, 40.0)

    return pred

def run_mean(hist_sens, last_n=None):
    """
    過去の値の平均（last_n を指定すると直近 last_n 回の平均）
    Input: (N, k, 52) / Output: (N, 52)
    """
    h = hist_sens if last_n is None else hist_sens[:, -last_n:, :]
    return h.mean(axis=1)

def run_ses(hist_sens, alpha=0.5):
    """
    単純指数平滑化（alpha は事前固定。目標値でのチューニングはしない）
    Input: (N, k, 52) / Output: (N, 52)
    """
    level = hist_sens[:, 0, :].copy()
    for j in range(1, hist_sens.shape[1]):
        level = alpha * hist_sens[:, j, :] + (1 - alpha) * level
    return level

def run_shrunk_plr(hist_sens, hist_times, target_time, clip=True):
    """
    傾きを縮めた PLR（経験ベイズ）
    各点の傾き b を w * b に縮める。w = tau2 / (tau2 + se2)
      se2  : その点の傾きの分散（残差分散 / Sxx）
      tau2 : 全眼・全点の傾きの真の分散（var(b) - mean(se2)、下限0）
    tau2 は過去の検査だけから推定するので、目標値の情報は使わない。
    """
    N, k, _ = hist_sens.shape
    t = hist_times[:, :, None]                         # (N, k, 1)
    t_mean = t.mean(axis=1, keepdims=True)
    y_mean = hist_sens.mean(axis=1, keepdims=True)     # (N, 1, 52)
    sxx = np.sum((t - t_mean) ** 2, axis=1)            # (N, 1)
    sxx = np.maximum(sxx, 1e-6)
    slope = np.sum((t - t_mean) * (hist_sens - y_mean), axis=1) / sxx  # (N, 52)
    fitted = y_mean + slope[:, None, :] * (t - t_mean)
    resid_var = np.sum((hist_sens - fitted) ** 2, axis=1) / (k - 2)    # (N, 52)
    se2 = resid_var / sxx
    tau2 = max(float(np.var(slope) - np.mean(se2)), 0.0)
    w = tau2 / (tau2 + se2 + 1e-12)
    t_tgt = np.asarray(target_time, dtype=np.float32).reshape(N, 1)
    pred = y_mean[:, 0, :] + w * slope * (t_tgt - t_mean[:, 0, :])
    if clip:
        pred = np.clip(pred, 0.0, 40.0)
    return pred.astype(np.float32)

def all_baselines(hist_sens, hist_times, target_times):
    """全ベースラインの予測を辞書で返す（すべて 0–40 dB に丸める）"""
    preds = {
        "LOCF": run_locf(hist_sens),
        "Mean": run_mean(hist_sens),
        "MeanLast2": run_mean(hist_sens, last_n=2),
        "SES_a0.5": run_ses(hist_sens, alpha=0.5),
        "PLR": run_plr(hist_sens, hist_times, target_times, clip=False),
        "ShrunkPLR": run_shrunk_plr(hist_sens, hist_times, target_times, clip=False),
    }
    return {name: np.clip(p, 0.0, 40.0).astype(np.float32) for name, p in preds.items()}

def evaluate_predictions(y_true, y_pred):
    """
    各眼の MAE, RMSE を算出
    y_true: (N, 52)
    y_pred: (N, 52)
    Returns:
      eye_mae: (N,)
      eye_rmse: (N,)
    """
    abs_err = np.abs(y_true - y_pred)
    eye_mae = np.mean(abs_err, axis=1)
    eye_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=1))
    return eye_mae, eye_rmse

COHORTS = ["k3", "k4", "k5", "k3_skip1", "k4_skip1", "k5_skip1"]

def test_on_cohort(cohort, processed_dir):
    data = np.load(processed_dir / f"cohort_{cohort}.npz")
    hist_sens = data["HistSens"]      # (N, k, 52)
    hist_times = data["HistTimes"]    # (N, k)
    target_sens = data["TargetSens"]  # (N, 52)
    target_times = hist_times[:, -1] + data["LeadTime"]

    N, k, _ = hist_sens.shape
    print(f"\n=== Baselines: {cohort} (k={k}, N={N} eyes) ===")

    pred_dir = processed_dir / "preds"
    pred_dir.mkdir(exist_ok=True)
    rows = []
    for name, pred in all_baselines(hist_sens, hist_times, target_times).items():
        np.save(pred_dir / f"{cohort}__{name}.npy", pred)
        mae, rmse = evaluate_predictions(target_sens, pred)
        print(f"{name:10s} MAE = {mae.mean():.3f} dB | RMSE = {rmse.mean():.3f} dB")
        rows.append({"cohort": cohort, "k": k, "N": N, "model": name,
                     "MAE": float(mae.mean()), "RMSE": float(rmse.mean())})
    return rows

if __name__ == "__main__":
    processed_dir = Path("plan1/data/processed")
    all_results = []
    for cohort in COHORTS:
        all_results += test_on_cohort(cohort, processed_dir)

    res_df = pd.DataFrame(all_results)
    out_csv = processed_dir / "baseline_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved baseline results to {out_csv}")
