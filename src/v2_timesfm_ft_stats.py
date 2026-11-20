"""
事後解析（analysis_plan_v2.md の逸脱の記録、2026-10-02「TimesFM 2.5 の追加学習」）の集計。記述的、多重性の調整なし。
追加学習した TimesFM 2.5 の MAE と、基準・ゼロショット TimesFM 2.5・指数平滑化・追加学習した Chronos-2 との差（患者単位ブートストラップ）、
k 別の指数平滑化との差、予測区間の被覆率と幅。

実行：PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_ft_stats.py [--lora]
出力：plan1/results/v2/posthoc_timesfm_ft.csv、posthoc_timesfm_ft_intervals.csv（--lora では posthoc_timesfm_ftlora*.csv。
LoRA 版は全層版との比較も加える。--eyes5 では posthoc_timesfm_ft5*.csv。1 ステップ 5 眼の全層版を、256 眼の全層版・LoRA 版とも比べる）
"""
import argparse
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, load_long, compare

TFT, TZS, SES, CFT = "timesfm25-uni-ft", "timesfm25-uni", "SES_a0.5", "chronos2-multi-ft"
COMPARATORS = [REF, TZS, SES, CFT]


def main(lora=False, eyes5=False):
    global TFT, COMPARATORS
    assert not (lora and eyes5)
    others = ()
    if lora:
        TFT, COMPARATORS, others = "timesfm25-uni-ftlora", COMPARATORS + ["timesfm25-uni-ft"], ("timesfm25-uni-ft",)
    if eyes5:
        others = ("timesfm25-uni-ft", "timesfm25-uni-ftlora")
        TFT, COMPARATORS = "timesfm25-uni-ft5", COMPARATORS + list(others)
    tag = "timesfm_ft5" if eyes5 else "timesfm_ftlora" if lora else "timesfm_ft"
    meta, err = load_long([TFT] + COMPARATORS)
    rows = []
    for h in D.HS:
        for c in COMPARATORS:
            r = compare(err, meta, (meta.h == h).to_numpy(), TFT, c); r.update(k="3-10 pooled", h=h); rows.append(r)
    for k in D.KS:
        for c in (REF, SES, CFT):
            r = compare(err, meta, ((meta.h == 1) & (meta.k == k)).to_numpy(), TFT, c); r.update(k=k, h=1); rows.append(r)
    df = pd.DataFrame(rows)[["k", "h", "reference", "n", "patients", "MAE_method", "MAE_reference", "diff", "lo95", "hi95", "lo90", "hi90", "p"]]
    df = df.rename(columns={"reference": "comparator", "MAE_method": "MAE_timesfm_ft", "MAE_reference": "MAE_comparator", "p": "p_unadjusted"})
    df.to_csv(RES / f"posthoc_{tag}.csv", index=False)
    print(df.round(3).to_string(index=False))

    iv = []
    for m in (TFT, TZS, CFT) + others:
        for h in D.HS:
            in80 = in40 = w80 = w40 = n = 0.0
            for k in D.KS:
                z = np.load(D.OUT / f"samples_k{k}.npz"); q = np.load(PRED / f"k{k}__{m}__q.npy")
                ok = ~np.isnan(z["tt"][:, h - 1]); y = z["tgt"][ok, h - 1]; qq = q[ok, h - 1]
                in80 += ((y >= qq[..., 0]) & (y <= qq[..., 8])).sum(); in40 += ((y >= qq[..., 2]) & (y <= qq[..., 6])).sum()
                w80 += (qq[..., 8] - qq[..., 0]).sum(); w40 += (qq[..., 6] - qq[..., 2]).sum(); n += y.size
            iv.append(dict(method=m, h=h, cover_80=in80 / n, cover_40=in40 / n, width_80=w80 / n, width_40=w40 / n))
    iv = pd.DataFrame(iv)
    iv.to_csv(RES / f"posthoc_{tag}_intervals.csv", index=False)
    print(iv.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--eyes5", action="store_true")
    a = ap.parse_args()
    main(a.lora, a.eyes5)
