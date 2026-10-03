"""
将来の課題：視野進行検出（Progression Detection）の評価プロトコル
点別感度予測（Pointwise MAE）から臨床的な視野進行判定への展開。

判定基準：
1. MD（Mean Deviation 相当：52点の平均感度）の変化率（dB/year）または累積変化量（dB）
2. 進行の定義：実測値において次回検査までに MD が臨床的閾値（例: -1.0 dB 以上悪化）を超えて低下した眼
3. 指標：ROC-AUC, PR-AUC, 90% 特異度における感度（Sensitivity at 90% Specificity）

限界：基準は直近 1 回の測定値なので、その測定ノイズ（平均への回帰）がラベルに入る。結果の解釈に注意。
注意：本スクリプトはプロトコル定義・検証用コードであり、原稿では「今後の課題（Discussion）」として言及。
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

import v2_data as D

PRED = D.OUT / "preds"
RES = Path("plan1/results/v2")


def evaluate_progression_detection(threshold_db=-1.0):
    """
    threshold_db: 実測 MD 変化量がこの値未満（例: -1.0 dB 以上の低下）を真の進行とする
    """
    methods = [
        "Mean", "MeanDrift", "SES_a0.5", "Mixed", "Ridge", "GRU",
        "chronos2-multi-ft", "chronos2-multi", "timesfm25-uni", "PLR"
    ]
    results = []

    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz")
        meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")

        # h=1 (1 step ahead)
        ok = ~np.isnan(z["tt"][:, 0])
        hist_md = z["hist"][ok, -1].mean(1)      # 直近入力検査の平均感度 (N,)
        tgt_md = z["tgt"][ok, 0].mean(1)         # 目標検査の実測平均感度 (N,)
        true_change = tgt_md - hist_md           # 実測MD変化量 (dB)

        # 真の進行ラベル（悪化幅が threshold_db を超える）
        y_true = (true_change <= threshold_db).astype(int)
        n_progressors = int(y_true.sum())
        if n_progressors < 5:
            continue

        for m in methods:
            p_file = PRED / f"k{k}__{m}.npy"
            if not p_file.exists():
                continue
            pred = np.load(p_file)
            pred_md = pred[ok, 0].mean(1)
            pred_change = pred_md - hist_md

            # 悪化予測スコア（値が負に大きいほど進行と予測 -> 反転してスコア化）
            score = -pred_change

            try:
                roc = roc_auc_score(y_true, score)
                pr_auc = average_precision_score(y_true, score)
                fpr, tpr, _ = roc_curve(y_true, score)
                sens90 = float(tpr[fpr <= 0.10].max())  # 特異度 90% 以上での最大の感度
            except ValueError:
                roc, pr_auc, sens90 = np.nan, np.nan, np.nan

            results.append(dict(
                k=k,
                method=m,
                threshold_db=threshold_db,
                n_total=len(y_true),
                n_progressors=n_progressors,
                prevalence=n_progressors / len(y_true),
                roc_auc=roc,
                pr_auc=pr_auc,
                sens_at_90spec=sens90,
            ))

    df = pd.DataFrame(results)
    return df


if __name__ == "__main__":
    print("=== Protocol for Visual Field Progression Detection ===")
    df = evaluate_progression_detection()
    print(df.head(20).to_string(index=False))
