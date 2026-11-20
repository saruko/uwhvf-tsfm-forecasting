"""
実査読リバッタル用の予備解析 (v) の集計：
単変量追加学習 Chronos-2（chronos2-uni-ft）を、多変量追加学習 Chronos-2（chronos2-multi-ft）、
ゼロショット単変量 Chronos-2（chronos2-uni）、5 眼/step 全層追加学習 TimesFM 2.5（timesfm25-uni-ft5）、
指数平滑化（SES_a0.5）、基準（MeanDrift）と比較する。

出力：
  plan1/results/v2/rebuttal_chronos2_uni_ft.csv
  plan1/results/v2/rebuttal_chronos2_uni_ft_intervals.csv
実行（作業ディレクトリは research_protocol_ML）：
  PYTHONPATH=plan1/src "$USERPROFILE/.venvs/research_ML_plan1-gpu/Scripts/python.exe" plan1/src/v2_finetune_uni_stats.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, N_BOOT, boot

NEW = "chronos2-uni-ft"
PRED_PH = D.OUT / "preds_posthoc"
COMPARATORS = ["chronos2-multi-ft", "chronos2-uni", "timesfm25-uni-ft5", "SES_a0.5", REF]
IV_METHODS = [NEW, "chronos2-multi-ft", "chronos2-uni", "timesfm25-uni-ft5"]


def pred_path(m, k, q=False):
    suf = "__q.npy" if q else ".npy"
    base = PRED_PH if m == NEW else PRED
    return base / f"k{k}__{m}{suf}"


def load_all():
    methods = [NEW] + COMPARATORS
    rows = []
    ae, sq, bias = {m: [] for m in methods}, {m: [] for m in methods}, {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz")
        meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        P = {m: np.load(pred_path(m, k)) for m in methods}
        for h in D.HS:
            ok = ~np.isnan(z["tt"][:, h - 1])
            mm = meta[ok].copy()
            mm["k"] = k
            mm["h"] = h
            rows.append(mm)
            y = z["tgt"][ok, h - 1]
            for m in methods:
                p = P[m][ok, h - 1]
                assert not np.isnan(p).any(), f"NaN in {m} k={k} h={h}"
                diff = p - y
                ae[m].append(np.abs(diff).mean(1))
                sq[m].append((diff ** 2).mean(1))
                bias[m].append(diff.mean(1))
    meta = pd.concat(rows, ignore_index=True)
    return (
        meta,
        {m: np.concatenate(v) for m, v in ae.items()},
        {m: np.concatenate(v) for m, v in sq.items()},
        {m: np.concatenate(v) for m, v in bias.items()},
    )


def rmse_boot_diff(sq_a, sq_b, pat):
    codes, idx = np.unique(pat, return_inverse=True)
    cnt = np.bincount(idx).astype(float)
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
    sa = np.bincount(idx, weights=sq_a)
    sb = np.bincount(idx, weights=sq_b)
    ra = np.sqrt(sa[draws].sum(1) / cnt[draws].sum(1))
    rb = np.sqrt(sb[draws].sum(1) / cnt[draws].sum(1))
    d = ra - rb
    return float(np.sqrt(sq_a.mean())), float(np.sqrt(sq_b.mean())), float(np.sqrt(sq_a.mean()) - np.sqrt(sq_b.mean())), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    meta, ae, sq, bias = load_all()
    pat = meta.PatID.to_numpy()
    rows = []

    # 1〜3 回先（k=3〜10 統合）および 1 回先 k 別
    subsets = [(f"h={h}", "3-10 pooled", (meta.h == h).to_numpy()) for h in D.HS]
    subsets += [(f"h=1, k={k}", str(k), ((meta.h == 1) & (meta.k == k)).to_numpy()) for k in D.KS]

    for label, k_label, mask in subsets:
        h_val = int(label.split("=")[1].split(",")[0])
        b_new = boot(bias[NEW][mask], pat[mask])
        for c in COMPARATORS:
            r = boot(ae[NEW][mask] - ae[c][mask], pat[mask])
            r_rmse_a, r_rmse_b, d_rmse, r_lo, r_hi = rmse_boot_diff(sq[NEW][mask], sq[c][mask], pat[mask])
            b_comp = boot(bias[c][mask], pat[mask])
            rows.append(dict(
                k=k_label,
                h=h_val,
                comparator=c,
                n=int(mask.sum()),
                patients=r["patients"],
                MAE_uni_ft=float(ae[NEW][mask].mean()),
                MAE_comparator=float(ae[c][mask].mean()),
                diff_MAE=r["diff"],
                lo95_MAE=r["lo95"],
                hi95_MAE=r["hi95"],
                RMSE_uni_ft=r_rmse_a,
                RMSE_comparator=r_rmse_b,
                diff_RMSE=d_rmse,
                lo95_RMSE=r_lo,
                hi95_RMSE=r_hi,
                bias_uni_ft=b_new["diff"],
                bias_comparator=b_comp["diff"],
                p_unadjusted=r["p"],
            ))

    df = pd.DataFrame(rows)
    out_csv = RES / "rebuttal_chronos2_uni_ft.csv"
    df.to_csv(out_csv, index=False)
    print("=== MAE / RMSE comparisons ===")
    print(df[df.k == "3-10 pooled"][["h", "comparator", "n", "MAE_uni_ft", "MAE_comparator", "diff_MAE", "lo95_MAE", "hi95_MAE", "diff_RMSE", "lo95_RMSE", "hi95_RMSE"]].round(3).to_string(index=False))
    print("\n=== k-specific h=1 vs chronos2-multi-ft and SES_a0.5 ===")
    sub = df[(df.k != "3-10 pooled") & (df.comparator.isin(["chronos2-multi-ft", "SES_a0.5"]))]
    print(sub[["k", "comparator", "MAE_uni_ft", "MAE_comparator", "diff_MAE", "lo95_MAE", "hi95_MAE"]].round(3).to_string(index=False))

    iv = []
    for m in IV_METHODS:
        for h in D.HS:
            in80 = in40 = w80 = w40 = n = 0.0
            for k in D.KS:
                z = np.load(D.OUT / f"samples_k{k}.npz")
                q = np.load(pred_path(m, k, q=True))
                ok = ~np.isnan(z["tt"][:, h - 1])
                y = z["tgt"][ok, h - 1]
                qq = q[ok, h - 1]
                in80 += ((y >= qq[..., 0]) & (y <= qq[..., 8])).sum()
                in40 += ((y >= qq[..., 2]) & (y <= qq[..., 6])).sum()
                w80 += (qq[..., 8] - qq[..., 0]).sum()
                w40 += (qq[..., 6] - qq[..., 2]).sum()
                n += y.size
            iv.append(dict(method=m, h=h, cover_80=in80 / n, cover_40=in40 / n, width_80=w80 / n, width_40=w40 / n))
    iv_df = pd.DataFrame(iv)
    out_iv = RES / "rebuttal_chronos2_uni_ft_intervals.csv"
    iv_df.to_csv(out_iv, index=False)
    print("\n=== Uncalibrated intervals ===")
    print(iv_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
