"""
事後解析 (n)（analysis_plan_v2.md の逸脱の記録、2026-11-14）：ゼロショット 9 構成と指数平滑の比較（1 回先、保存済みの予測のみ）。
予測ごとに等しい重み（主解析と同じ）、k に等しい重み（(a) と同じ。患者を全 k で同時に再抽出）、k 別の差の最小値。
出力：results/v2/posthoc_zeroshot_vs_ses.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_zeroshot_vs_ses.py
"""
import numpy as np
import pandas as pd

import v2_data as D
import v2_posthoc_1114 as Q
from v2_stats import boot, N_BOOT, RES

ZS = ["chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time", "timesfm25-uni",
      "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni"]
SES = "SES_a0.5"


def k_equal(d, pat, kk):
    codes, idx = np.unique(pat, return_inverse=True)
    S = np.zeros((len(codes), len(D.KS))); C = np.zeros_like(S)
    for j, k in enumerate(D.KS):
        m = kk == k
        S[:, j] = np.bincount(idx[m], weights=d[m], minlength=len(codes)); C[:, j] = np.bincount(idx[m], minlength=len(codes))
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), (N_BOOT, len(codes)))
    b = (S[draws].sum(1) / C[draws].sum(1)).mean(1)
    return (S.sum(0) / C.sum(0)).mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    meta, err, _ = Q.load_h1(ZS + [SES])
    pat, kk = meta.PatID.to_numpy(), meta.k.to_numpy()
    rows = []
    for m in ZS:
        d = err[m] - err[SES]
        r = boot(d, pat)
        ke, klo, khi = k_equal(d, pat, kk)
        byk = {k: d[kk == k].mean() for k in D.KS}
        kmin = min(byk, key=byk.get)
        rows.append(dict(method=m, n=len(d), diff=r["diff"], lo95=r["lo95"], hi95=r["hi95"], kequal_diff=ke, kequal_lo95=klo,
                         kequal_hi95=khi, min_k_diff=byk[kmin], min_k=kmin))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_zeroshot_vs_ses.csv", index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
