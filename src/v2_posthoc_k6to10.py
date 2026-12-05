"""
事後解析（analysis_plan_v2.md 2026-11-28 の項、実行前に記録）：予備検討に使っていない k = 6〜10 の 1 回先予測に限った比較。
保存済みの予測（data/processed/v2/preds/）だけを使う。記述的で、検定による判定はしない。

実行（リポジトリ直下）：PYTHONPATH=plan1/src $USERPROFILE/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_posthoc_k6to10.py
出力：plan1/results/v2/posthoc_k6to10.csv
"""
import pandas as pd

from v2_stats import REF, RES, compare, load_long

PAIRS = [
    ("chronos2-multi-ft", "SES_a0.5"),
    ("chronos2-multi-ft", REF),
    ("timesfm25-uni", "SES_a0.5"),
    ("timesfm25-uni", REF),
]


def main():
    assert REF == "MeanDrift", REF
    methods = sorted({m for p in PAIRS for m in p})
    meta, err = load_long(methods)
    mask = ((meta.h == 1) & meta.k.between(6, 10)).to_numpy()
    rows = [compare(err, meta, mask, a, b) for a, b in PAIRS]
    out = pd.DataFrame(rows)[["method", "reference", "MAE_method", "MAE_reference", "diff", "lo95", "hi95", "lo90", "hi90", "n", "patients"]]
    out.to_csv(RES / "posthoc_k6to10.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
