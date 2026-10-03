"""
将来の課題：Rolling-Origin（時間経過途中からの予測）評価プロトコル

背景：
現行のプロトコルでは各眼の「初回から k 回の検査（first k tests）」を入力としている。
実際の臨床現場では、既に多数回（例: 10回以上）通院している患者の「直近 k 回（t-k+1 〜 t 回目）」から
次回（t+1 回目）を予測するタスクも重要である。

本スクリプトは、眼ごとの縦断データからスライディング窓（sliding windows）を抽出し、
任意の経過時点（rolling-origin）からの予測性能を評価するプロトコルを実装する。

注意：本スクリプトはプロトコル定義用コードであり、原稿では「今後の課題（Discussion）」として言及。
"""
from pathlib import Path
import numpy as np
import pandas as pd

import v2_data as D

RES = Path("plan1/results/v2")


def extract_rolling_windows(eyes, k=5, h=1):
    """
    全経過（n >= k + h 回）を持つ眼から、すべての連続する長さ k の入力窓と h ステップ先の目標を抽出する。
    """
    inputs, targets, time_inputs, time_targets, metadata = [], [], [], [], []

    for eid, eye in eyes.items():
        sens = eye["sens"]      # (n_tests, 52)
        times = eye["times"]    # (n_tests,)
        n = len(times)
        if n < k + h:
            continue

        # 各開始位置 start_idx (0, 1, ..., n - k - h) から窓を作成
        for start in range(n - k - h + 1):
            inp = sens[start : start + k]
            tgt = sens[start + k + h - 1]
            t_inp = times[start : start + k]
            t_tgt = times[start + k + h - 1]

            inputs.append(inp)
            targets.append(tgt)
            time_inputs.append(t_inp)
            time_targets.append(t_tgt)
            metadata.append(dict(
                eye_id=eid,
                pat_id=eye["pat"],
                start_index=start,
                is_first_window=(start == 0),
            ))

    return (
        np.array(inputs, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(time_inputs, dtype=np.float64),
        np.array(time_targets, dtype=np.float64),
        pd.DataFrame(metadata),
    )


def compare_first_vs_rolling_baseline(k=5):
    """
    ベースライン手法（Mean, LOCF）について、
    「最初の k 回（first k tests）」と「経過途中の窓（rolling origin, start > 0）」の予測精度を比較。
    """
    eyes = D.load_eyes()
    inputs, targets, _, _, meta = extract_rolling_windows(eyes, k=k, h=1)

    # 単純なベースライン
    pred_mean = inputs.mean(1)
    pred_locf = inputs[:, -1]

    err_mean = np.abs(pred_mean - targets).mean(1)
    err_locf = np.abs(pred_locf - targets).mean(1)

    meta["mae_mean"] = err_mean
    meta["mae_locf"] = err_locf

    summary = meta.groupby("is_first_window")[["mae_mean", "mae_locf"]].agg(["count", "mean", "std"])
    print(f"=== Rolling-origin vs First-window MAE (k={k}, h=1) ===")
    print(summary)
    return summary


if __name__ == "__main__":
    compare_first_vs_rolling_baseline()
