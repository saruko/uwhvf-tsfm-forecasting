"""
保存済み予測からの再集計（すべて実行後に記録した事後解析）。
新規の学習・推論は一切行わず、v2_stats.py / v2_rmse_bias.py と同一の患者単位ブートストラップ（N_BOOT=2000, SEED=20261002）を使用する。

出力（plan1/results/v2/）：
  1. posthoc_rmse_vs_ridge.csv        : 20 構成＋TimesFM 2.5 FT 3 版の RMSE、および Ridge との差（元値・40 dB クリップ両対応）
  2. posthoc_yearbin_h1.csv           : h=1 のみに限定した経過時間（<1.5, 1.5–2.5, >=2.5 y）別 MAE 差（vs 基準、および FT vs GRU/Ridge/SES）
  3. posthoc_yearbin_pool_comp.csv    : Fig. 3 プール（h=1–3）における各経過時間区分の h 構成比
  4. posthoc_train_elig_strata.csv    : k=3, 4 の総検査数（4–5 回 vs >=6 回）別 MAE と差・差の差（interaction）
  5. posthoc_pi_onesided.csv          : 予測区間全 12 行（+ FT 256眼版）の片側逸脱率（y < q10, y > q90）および 0 dB 同値率
  6. posthoc_fold_variation.csv       : 5 分割それぞれのホールドアウト評価での主要比較（C1–C6, FT vs SES）の MAE 差
  7. posthoc_regular_k_dist.csv       : Regular intervals（1,177 件）および全体の k 分布
  8. posthoc_zeroshot_vs_ses_min_k_ci.csv : Table S6A 最小差 k におけるゼロショット vs SES の 95% CI

実行（作業ディレクトリは research_protocol_ML）：
  %USERPROFILE%\\.venvs\\research_ML_plan1\\Scripts\\python.exe plan1/src/v2_posthoc_reanalysis.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, N_BOOT, boot, compare, load_long, methods_available
from v2_clip40 import METHODS

TABLE_S3_METHODS = [
    "Mean", "SES_a0.5", "Mixed", "Ridge", "GRU",
    "chronos2-multi-ft", "chronos2-multi", "timesfm25-uni", "PLR",
]
TABLE_S5_METHODS = [
    "chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi",
    "chronos2-multi-time", "timesfm25-uni", "timesfm3-uni", "timesfm3-multi",
    "moirai2-small-uni", "chronos2-multi-ft", "timesfm25-uni-ftlora", "timesfm25-uni-ft5",
]
ZS_METHODS = [
    "chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi",
    "chronos2-multi-time", "timesfm25-uni", "timesfm3-uni", "timesfm3-multi",
    "moirai2-small-uni",
]


def load_h1_raw(methods):
    """h=1 の評価予測値・実測値・メタ情報を一括読込。"""
    ys, pats, ks, folds, leads, regs, eids = [], [], [], [], [], [], []
    P = {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz")
        meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        assert ok.all(), f"k={k} has NaN at h=1"
        ys.append(z["tgt"][ok, 0])
        pats.append(meta.PatID.to_numpy()[ok])
        eids.append(meta.EyeID.to_numpy()[ok])
        folds.append(meta.fold.to_numpy()[ok])
        regs.append(meta.regular.to_numpy()[ok])
        leads.append(z["tt"][ok, 0] - z["ht"][ok, -1])
        ks.append(np.full(ok.sum(), k))
        for m in methods:
            P[m].append(np.load(PRED / f"k{k}__{m}.npy")[ok, 0])
    meta_df = pd.DataFrame({
        "PatID": np.concatenate(pats),
        "EyeID": np.concatenate(eids),
        "fold": np.concatenate(folds),
        "regular": np.concatenate(regs),
        "lead": np.concatenate(leads),
        "k": np.concatenate(ks),
    })
    return np.concatenate(ys), meta_df, {m: np.concatenate(v) for m, v in P.items()}


def run_rmse_vs_ridge(y, pat, P):
    """1. Ridge との RMSE 差（元値および 40 dB クリップ実測値）。"""
    codes, idx = np.unique(pat, return_inverse=True)
    cnt = np.bincount(idx).astype(float)
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))

    rows = []
    for lab, tgt in (("original", y), ("clipped40", np.minimum(y, 40.0))):
        sq = {m: ((P[m] - tgt) ** 2).mean(1) for m in METHODS}
        S = {m: np.bincount(idx, weights=sq[m]) for m in METHODS}
        rmse_obs = {m: float(np.sqrt(sq[m].mean())) for m in METHODS}
        rmse_b = {m: np.sqrt(S[m][draws].sum(1) / cnt[draws].sum(1)) for m in METHODS}
        for m in METHODS:
            r = dict(target=lab, method=m, RMSE=rmse_obs[m])
            if m != "Ridge":
                d_b = rmse_b[m] - rmse_b["Ridge"]
                p = max(2 * min((d_b <= 0).mean(), (d_b >= 0).mean()), 1 / N_BOOT)
                r.update(
                    RMSE_Ridge=rmse_obs["Ridge"],
                    diff_vs_Ridge=rmse_obs[m] - rmse_obs["Ridge"],
                    lo95=float(np.percentile(d_b, 2.5)),
                    hi95=float(np.percentile(d_b, 97.5)),
                    lo90=float(np.percentile(d_b, 5.0)),
                    hi90=float(np.percentile(d_b, 95.0)),
                    p=float(min(p, 1.0)),
                )
            rows.append(r)

    df = pd.DataFrame(rows)
    # 既存 CSV との一致検証
    prev = pd.read_csv(RES / "posthoc_rmse_bias.csv").set_index("method")
    orig = df[df.target == "original"].set_index("method")
    max_diff = (orig["RMSE"] - prev.loc[orig.index, "RMSE"]).abs().max()
    assert max_diff < 1e-5, f"RMSE mismatch vs posthoc_rmse_bias.csv: {max_diff}"
    df.to_csv(RES / "posthoc_rmse_vs_ridge.csv", index=False)
    return df


def run_yearbin_h1(meta_all, err_all):
    """2. h=1 のみでの経過時間別 MAE 比較、および Fig. 3 プールの h 構成比。"""
    h1 = (meta_all.h == 1).to_numpy()
    rows = []
    for yb in ["<1.5 y", "1.5-2.5 y", ">=2.5 y"]:
        mk = h1 & (meta_all.year_bin == yb).to_numpy()
        for m in TABLE_S3_METHODS + ["MeanDrift"]:
            if m != REF:
                r = compare(err_all, meta_all, mk, m, REF)
            else:
                r = dict(
                    diff=0.0, lo95=np.nan, hi95=np.nan, lo90=np.nan, hi90=np.nan,
                    p=np.nan, n=int(mk.sum()), patients=int(meta_all.PatID[mk].nunique()),
                    method=m, reference=REF,
                    MAE_method=float(err_all[m][mk].mean()),
                    MAE_reference=float(err_all[m][mk].mean()),
                )
            r.update(year_bin=yb, kind="vs_benchmark")
            rows.append(r)
        # FT vs GRU, Ridge, SES の直接比較
        for comp in ("GRU", "Ridge", "SES_a0.5", "Mixed"):
            r = compare(err_all, meta_all, mk, "chronos2-multi-ft", comp)
            r.update(year_bin=yb, kind="ft_vs_comparator")
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_yearbin_h1.csv", index=False)

    # Fig. 3 プールにおける h の構成比
    comp_rows = []
    for yb in ["<1.5 y", "1.5-2.5 y", ">=2.5 y"]:
        sub = meta_all[meta_all.year_bin == yb]
        tot = len(sub)
        for h in D.HS:
            cnt = int((sub.h == h).sum())
            comp_rows.append(dict(year_bin=yb, h=h, count=cnt, total=tot, pct=100.0 * cnt / tot))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RES / "posthoc_yearbin_pool_comp.csv", index=False)
    return df, comp_df


def run_train_elig_strata(meta_all, err_all):
    """3. k=3, 4 における総検査数（4–5 回 vs >=6 回）別 MAE と差の差。"""
    eyes_ge6 = set(pd.read_csv(D.OUT / "meta_k5.csv")["EyeID"])
    h1 = (meta_all.h == 1).to_numpy()
    in_ge6 = meta_all.EyeID.isin(eyes_ge6).to_numpy()
    target_methods = ["MeanDrift", "SES_a0.5", "Mixed", "Ridge", "GRU", "chronos2-multi-ft"]

    rows = []
    for k in (3, 4):
        for grp, grp_mask in (("4-5 tests", ~in_ge6), (">=6 tests", in_ge6)):
            mk = h1 & (meta_all.k == k).to_numpy() & grp_mask
            for m in target_methods:
                for ref in (REF, "SES_a0.5"):
                    if m == ref:
                        r = dict(
                            diff=0.0, lo95=np.nan, hi95=np.nan, lo90=np.nan, hi90=np.nan,
                            p=np.nan, n=int(mk.sum()), patients=int(meta_all.PatID[mk].nunique()),
                            method=m, reference=ref,
                            MAE_method=float(err_all[m][mk].mean()),
                            MAE_reference=float(err_all[ref][mk].mean()),
                        )
                    else:
                        r = compare(err_all, meta_all, mk, m, ref)
                    r.update(k=k, stratum=grp, kind="within_stratum")
                    rows.append(r)

        # 差の差（>=6 群の (ft - ref) マイナス 4-5 群の (ft - ref)）を共通患者ブートストラップで推定
        mk_all = h1 & (meta_all.k == k).to_numpy()
        pats = meta_all.PatID.to_numpy()[mk_all]
        g6 = in_ge6[mk_all]
        codes, idx = np.unique(pats, return_inverse=True)
        draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
        for ref in (REF, "SES_a0.5"):
            d = err_all["chronos2-multi-ft"][mk_all] - err_all[ref][mk_all]
            s6 = np.bincount(idx[g6], weights=d[g6], minlength=len(codes))
            c6 = np.bincount(idx[g6], minlength=len(codes)).astype(float)
            s4 = np.bincount(idx[~g6], weights=d[~g6], minlength=len(codes))
            c4 = np.bincount(idx[~g6], minlength=len(codes)).astype(float)
            obs_6 = d[g6].mean()
            obs_4 = d[~g6].mean()
            obs_int = float(obs_6 - obs_4)
            b_int = (s6[draws].sum(1) / c6[draws].sum(1)) - (s4[draws].sum(1) / c4[draws].sum(1))
            p = max(2 * min((b_int <= 0).mean(), (b_int >= 0).mean()), 1 / N_BOOT)
            rows.append(dict(
                diff=obs_int,
                lo95=float(np.percentile(b_int, 2.5)),
                hi95=float(np.percentile(b_int, 97.5)),
                lo90=float(np.percentile(b_int, 5.0)),
                hi90=float(np.percentile(b_int, 95.0)),
                p=float(min(p, 1.0)),
                n=int(mk_all.sum()),
                patients=len(codes),
                method="chronos2-multi-ft",
                reference=ref,
                MAE_method=np.nan,
                MAE_reference=np.nan,
                k=k,
                stratum="interaction (>=6 minus 4-5)",
                kind="interaction",
            ))

    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_train_elig_strata.csv", index=False)
    return df


def run_pi_onesided():
    """4. 全 12 行（+ FT 256眼版）の予測区間片側逸脱率および 0 dB 同値率。"""
    all_q_methods = TABLE_S5_METHODS + ["timesfm25-uni-ft"]
    rows = []
    for m in all_q_methods:
        for h in D.HS:
            in80 = below10 = above90 = tie0 = n = 0
            in40 = below30 = above70 = 0
            w80 = w40 = 0.0
            for k in D.KS:
                z = np.load(D.OUT / f"samples_k{k}.npz")
                q = np.load(PRED / f"k{k}__{m}__q.npy")
                ok = ~np.isnan(z["tt"][:, h - 1])
                y = z["tgt"][ok, h - 1]
                qq = q[ok, h - 1]
                # 0–40 dB 範囲および非交差の検査
                assert qq.min() >= 0.0 and qq.max() <= 40.0, (m, k, h, qq.min(), qq.max())
                assert (np.diff(qq, axis=-1) >= -1e-6).all(), f"Unsorted quantiles: {m} k={k} h={h}"
                q10, q30, q70, q90 = qq[..., 0], qq[..., 2], qq[..., 6], qq[..., 8]
                in80 += int(((y >= q10) & (y <= q90)).sum())
                below10 += int((y < q10).sum())
                above90 += int((y > q90).sum())
                tie0 += int(((y == 0.0) & (q10 == 0.0)).sum())
                in40 += int(((y >= q30) & (y <= q70)).sum())
                below30 += int((y < q30).sum())
                above70 += int((y > q70).sum())
                w80 += float((q90 - q10).sum())
                w40 += float((q70 - q30).sum())
                n += int(y.size)
            assert in80 + below10 + above90 == n
            rows.append(dict(
                method=m,
                in_table_s5=(m in TABLE_S5_METHODS),
                h=h,
                n_locations=n,
                cover_80=in80 / n,
                below_10=below10 / n,
                above_90=above90 / n,
                zero_tie_q10=tie0 / n,
                width_80=w80 / n,
                cover_40=in40 / n,
                below_30=below30 / n,
                above_70=above70 / n,
                width_40=w40 / n,
            ))

    df = pd.DataFrame(rows)
    # 既存 CSV との一致検証
    prev_cov = pd.read_csv(RES / "interval_coverage.csv")
    merged = df.merge(prev_cov, on=["method", "h"], suffixes=("", "_prev"))
    assert (merged["cover_80"] - merged["cover_80_prev"]).abs().max() < 1e-6
    assert (merged["cover_40"] - merged["cover_40_prev"]).abs().max() < 1e-6
    df.to_csv(RES / "posthoc_pi_onesided.csv", index=False)
    return df


def run_fold_variation(meta_all, err_all):
    """5. 5 分割それぞれのホールドアウト評価での主要比較 MAE 差。"""
    h1 = (meta_all.h == 1).to_numpy()
    pairs = [
        ("C1", "chronos2-multi-ft", "chronos2-multi"),
        ("C2", "chronos2-multi-ft", REF),
        ("C3", "Ridge", REF),
        ("C4", "GRU", REF),
        ("C5", "Mixed", REF),
        ("C6", "timesfm25-uni", REF),
        ("FT_vs_SES", "chronos2-multi-ft", "SES_a0.5"),
    ]
    rows = []
    for f in range(D.N_FOLDS):
        mk = h1 & (meta_all.fold == f).to_numpy()
        for cid, a, b in pairs:
            rows.append(dict(
                fold=f,
                comparison=cid,
                method=a,
                comparator=b,
                n=int(mk.sum()),
                patients=int(meta_all.PatID[mk].nunique()),
                MAE_method=float(err_all[a][mk].mean()),
                MAE_comparator=float(err_all[b][mk].mean()),
                diff=float((err_all[a][mk] - err_all[b][mk]).mean()),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_fold_variation.csv", index=False)
    return df


def run_aux_checks(meta_h1, meta_all, err_all):
    """補助1: Regular intervals の k 構成比。補助2: Table S6A 最小差 k の 95% CI。"""
    reg_rows = []
    reg_mask = meta_h1.regular.to_numpy()
    tot_all = len(meta_h1)
    tot_reg = int(reg_mask.sum())
    assert tot_reg == 1177 and tot_all == 9281
    for k in D.KS:
        mk = (meta_h1.k == k).to_numpy()
        n_all = int(mk.sum())
        n_reg = int((mk & reg_mask).sum())
        reg_rows.append(dict(
            k=k,
            n_all=n_all,
            pct_all=100.0 * n_all / tot_all,
            n_regular=n_reg,
            pct_regular=100.0 * n_reg / tot_reg,
        ))
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(RES / "posthoc_regular_k_dist.csv", index=False)

    # Table S6A 最小差 k の 95% CI
    prev_s6a = pd.read_csv(RES / "posthoc_zeroshot_vs_ses.csv").set_index("method")
    h1 = (meta_all.h == 1).to_numpy()
    s6a_rows = []
    for m in ZS_METHODS:
        k_min = int(prev_s6a.loc[m, "min_k"])
        mk = h1 & (meta_all.k == k_min).to_numpy()
        r = compare(err_all, meta_all, mk, m, "SES_a0.5")
        assert abs(r["diff"] - prev_s6a.loc[m, "min_k_diff"]) < 1e-5
        r.update(min_k=k_min)
        s6a_rows.append(r)
    s6a_df = pd.DataFrame(s6a_rows)
    s6a_df.to_csv(RES / "posthoc_zeroshot_vs_ses_min_k_ci.csv", index=False)
    return reg_df, s6a_df


def main():
    pd.set_option("display.width", 220)
    methods_all = sorted(set(methods_available()) | set(METHODS))
    meta_all, err_all = load_long(methods_all)
    y_h1, meta_h1, P_h1 = load_h1_raw(METHODS)

    # 既存 primary_comparisons.csv との一致確認
    prim_prev = pd.read_csv(RES / "primary_comparisons.csv").set_index("id")
    h1 = (meta_all.h == 1).to_numpy()
    c2 = compare(err_all, meta_all, h1, "chronos2-multi-ft", REF)
    assert abs(c2["diff"] - prim_prev.loc["C2", "diff"]) < 1e-5

    print("=== 1. RMSE vs Ridge ===")
    rmse_df = run_rmse_vs_ridge(y_h1, meta_h1.PatID.to_numpy(), P_h1)
    print(rmse_df[rmse_df.method.isin(["chronos2-multi-ft", "GRU", "SES_a0.5", "MeanDrift", "Ridge"])].round(4).to_string(index=False))

    print("\n=== 2. Year-bin h=1 ONLY ===")
    yb_df, yb_comp = run_yearbin_h1(meta_all, err_all)
    print(yb_df[(yb_df.kind == "ft_vs_comparator") | (yb_df.method == "MeanDrift")].round(4).to_string(index=False))
    print("Pool h composition:")
    print(yb_comp.round(1).to_string(index=False))

    print("\n=== 3. Training-eligibility strata (k=3, 4) ===")
    elig_df = run_train_elig_strata(meta_all, err_all)
    print(elig_df[(elig_df.method == "chronos2-multi-ft") | (elig_df.method == "SES_a0.5") & (elig_df.reference == REF)].round(4).to_string(index=False))

    print("\n=== 4. PI One-sided miscoverage (h=1) ===")
    pi_df = run_pi_onesided()
    print(pi_df[pi_df.h == 1][["method", "in_table_s5", "cover_80", "below_10", "above_90", "zero_tie_q10", "width_80"]].round(4).to_string(index=False))

    print("\n=== 5. Fold variation (h=1) ===")
    fold_df = run_fold_variation(meta_all, err_all)
    summ = fold_df.groupby("comparison")["diff"].agg(["min", "max", "mean"])
    print(summ.round(4).to_string())

    print("\n=== 6. Auxiliary checks ===")
    reg_df, s6a_df = run_aux_checks(meta_h1, meta_all, err_all)
    print("Regular k dist:\n", reg_df.round(1).to_string(index=False))
    print("Table S6A min-k 95% CIs:\n", s6a_df[["method", "min_k", "n", "diff", "lo95", "hi95", "p"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
