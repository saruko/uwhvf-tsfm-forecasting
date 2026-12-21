"""
事後解析（analysis_plan_v2.md 2026-12-21 の項。計算を先に行い、その後に記録）：ゼロショット 9 構成とナイーブ予測（LOCF）の比較（1 回先）。
保存済みの予測（data/processed/v2/preds/）だけを使う。記述的で、検定による判定はしない。
予測ごとに等しい重み（主解析と同じ）と、k に等しい重み（v2_zeroshot_vs_ses.py と同じ）の 2 通り。

実行（リポジトリ直下）：PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_zeroshot_vs_naive.py
出力：plan1/results/v2/posthoc_zeroshot_vs_naive.csv
"""
import pandas as pd

import v2_posthoc_1114 as Q
from v2_stats import MARGIN, RES, boot
from v2_zeroshot_vs_ses import ZS, k_equal

NAIVE = "LOCF"


def main():
    meta, err, _ = Q.load_h1(ZS + [NAIVE])
    pat, kk = meta.PatID.to_numpy(), meta.k.to_numpy()
    rows = []
    for m in ZS:
        d = err[m] - err[NAIVE]
        r = boot(d, pat)
        ke, klo, khi = k_equal(d, pat, kk)
        rows.append(dict(method=m, n=len(d), MAE_method=err[m].mean(), MAE_naive=err[NAIVE].mean(), diff=r["diff"], lo95=r["lo95"], hi95=r["hi95"],
                         lo90=r["lo90"], hi90=r["hi90"], within_margin=r["lo90"] > -MARGIN and r["hi90"] < MARGIN,
                         kequal_diff=ke, kequal_lo95=klo, kequal_hi95=khi))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_zeroshot_vs_naive.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
