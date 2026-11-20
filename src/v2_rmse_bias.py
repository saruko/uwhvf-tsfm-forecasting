"""
探索的解析 (r)(s)（analysis_plan_v2.md の逸脱の記録、2026-11-15）：保存済みの予測（1 回先、k = 3〜10 まとめ）から、
(r) 20 構成と追加学習した TimesFM 2.5 の 3 版の RMSE と平均の偏り（予測 − 実測）。基準・指数平滑化との RMSE の差と偏りの 95% CI。
(s) ゼロショット 9 構成の、k 別の基準との MAE の差。
出力：results/v2/posthoc_rmse_bias.csv、posthoc_zeroshot_by_k.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_rmse_bias.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import boot, N_BOOT, REF, RES
from v2_clip40 import METHODS

ZS = ["chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time", "timesfm25-uni",
      "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni"]


def load():
    y, pat, kk, P = [], [], [], {m: [] for m in METHODS}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        y.append(z["tgt"][ok, 0]); pat.append(meta.PatID.to_numpy()[ok]); kk.append(np.full(ok.sum(), k))
        for m in METHODS:
            P[m].append(np.load(D.OUT / "preds" / f"k{k}__{m}.npy")[ok, 0])
    return np.concatenate(y), np.concatenate(pat), np.concatenate(kk), {m: np.concatenate(v) for m, v in P.items()}


def main():
    y, pat, kk, P = load()
    assert len(y) == 9281
    sq = {m: ((P[m] - y) ** 2).mean(1) for m in METHODS}      # 予測ごとの二乗誤差の平均（52 点）
    bias = {m: (P[m] - y).mean(1) for m in METHODS}
    ae = {m: np.abs(P[m] - y).mean(1) for m in METHODS}
    codes, idx = np.unique(pat, return_inverse=True)
    cnt = np.bincount(idx).astype(float)
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
    S = {m: np.bincount(idx, weights=sq[m]) for m in METHODS}
    rmse_b = {m: np.sqrt(S[m][draws].sum(1) / cnt[draws].sum(1)) for m in METHODS}
    rows = []
    for m in METHODS:
        b = boot(bias[m], pat)
        r = dict(method=m, MAE=ae[m].mean(), RMSE=np.sqrt(sq[m].mean()), bias=b["diff"], bias_lo95=b["lo95"], bias_hi95=b["hi95"])
        for c in (REF, "SES_a0.5"):
            if c != m:
                d = rmse_b[m] - rmse_b[c]
                r.update({f"RMSE_vs_{c}": r["RMSE"] - np.sqrt(sq[c].mean()), f"RMSE_vs_{c}_lo95": np.percentile(d, 2.5),
                          f"RMSE_vs_{c}_hi95": np.percentile(d, 97.5)})
        rows.append(r)
    df = pd.DataFrame(rows)
    df["rank_MAE"] = df.MAE.rank().astype(int); df["rank_RMSE"] = df.RMSE.rank().astype(int)
    df.to_csv(RES / "posthoc_rmse_bias.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.sort_values("RMSE").round(3).to_string())
    krows = []
    for m in ZS:
        for k in D.KS:
            mask = kk == k
            b = boot(ae[m][mask] - ae[REF][mask], pat[mask])
            krows.append(dict(method=m, k=k, n=int(mask.sum()), diff=b["diff"], lo95=b["lo95"], hi95=b["hi95"]))
    kd = pd.DataFrame(krows)
    kd.to_csv(RES / "posthoc_zeroshot_by_k.csv", index=False)
    kd["sign"] = np.where(kd.hi95 < 0, "better", np.where(kd.lo95 > 0, "worse", "nd"))
    print(kd.pivot(index="method", columns="k", values="sign").to_string())
    print(kd[kd.method == "chronos2-multi"].round(3).to_string())


if __name__ == "__main__":
    main()
