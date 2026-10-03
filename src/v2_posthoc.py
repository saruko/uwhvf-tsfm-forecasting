"""
事後解析（post-hoc）。解析計画 v2 には含まれない。
1. 固定コホート：k = 10 の 258 眼に限定し、同じ眼で k = 3〜10 を比較（生存バイアスの確認）
2. Method × k の交互作用（k = 10 の差 − k = 3 の差）の 95% CI。
   患者を 1 回の再標本化で k = 3 と k = 10 に共通に引く（同時ブートストラップ）。
   手法間の交互作用の差（fine-tuned Chronos-2 − 他手法）も同じ再標本で算出。全コホートと固定コホートの両方。
3. 主要比較 6 つの同等性判定を Bonferroni 型の (1 − 2α/6) CI（98.33%）で再判定
4. fine-tuned Chronos-2 対 指数平滑化（記述的比較：h = 1 の k まとめ、k 別、h 別）
5. Ridge の pooled MAE（予測数で重み付け）を元のグリッドと拡大グリッドで再計算

既存の予測値（plan1/data/processed/v2/preds）だけを使う。GPU は不要。
実行：PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc.py
出力：plan1/results/v2/posthoc_*.csv
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, MARGIN, N_BOOT, PRIMARY, load_long, boot, compare

FT, SES = "chronos2-multi-ft", "SES_a0.5"
METHODS = [REF, "Mean", SES, "Mixed", "Ridge", "GRU", FT, "chronos2-multi", "timesfm25-uni"]
INTERACTION = [FT, "GRU", "Ridge", SES, "Mixed", "timesfm25-uni", "chronos2-multi"]
ALPHA_BONF = 0.05 / len(PRIMARY)  # 片側ごとの水準。CI は (1 − 2 × 0.05 / 6)


def h1_errors(k, methods, eyes=None):
    """k の h = 1 サンプルについて、手法ごとの眼別 MAE と EyeID・PatID を返す"""
    z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
    ok = ~np.isnan(z["tt"][:, 0])
    if eyes is not None:
        ok &= meta.EyeID.isin(eyes).to_numpy()
    err = {m: np.abs(np.load(PRED / f"k{k}__{m}.npy")[ok, 0] - z["tgt"][ok, 0]).mean(1) for m in methods}
    return err, meta.EyeID.to_numpy()[ok], meta.PatID.to_numpy()[ok]


def fixed_cohort():
    """k = 10 で h = 1 の目標がある眼を固定し、同じ眼で k = 3〜10 の MAE と差を求める"""
    _, eyes10, _ = h1_errors(10, [REF])
    rows = []
    for k in D.KS:
        err, eyes, pat = h1_errors(k, METHODS, set(eyes10))
        assert len(eyes) == len(eyes10), f"k={k}: 固定コホートの眼数が一致しない ({len(eyes)} vs {len(eyes10)})"
        for m in METHODS:
            row = dict(k=k, method=m, eyes=len(eyes), patients=len(set(pat)), MAE=err[m].mean())
            for comp, tag in ((REF, "ref"), (SES, "ses")):
                if m != comp:
                    r = boot(err[m] - err[comp], pat)
                    row.update({f"diff_vs_{tag}": r["diff"], f"lo95_vs_{tag}": r["lo95"], f"hi95_vs_{tag}": r["hi95"]})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_fixed_cohort.csv", index=False)
    print(f"\n=== 固定コホート（{len(eyes10)} 眼）: MAE, h = 1 ===")
    print(df.pivot(index="method", columns="k", values="MAE").round(2).to_string())
    print("\n=== 固定コホート: reference との差 ===")
    print(df.pivot(index="method", columns="k", values="diff_vs_ref").round(2).to_string())
    return set(eyes10)


def interaction(eyes=None, label="full"):
    """交互作用 = (k = 10 の差) − (k = 3 の差)。患者を k 共通で再標本化する"""
    e3, _, p3 = h1_errors(3, INTERACTION + [REF], eyes)
    e10, _, p10 = h1_errors(10, INTERACTION + [REF], eyes)
    codes = np.unique(np.concatenate([p3, p10]))
    i3, i10 = np.searchsorted(codes, p3), np.searchsorted(codes, p10)
    c3 = np.bincount(i3, minlength=len(codes)).astype(float)
    c10 = np.bincount(i10, minlength=len(codes)).astype(float)
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
    C3, C10 = c3[draws].sum(1), c10[draws].sum(1)
    assert (C10 > 0).all()

    est, reps = {}, {}
    for m in INTERACTION:
        d3, d10 = e3[m] - e3[REF], e10[m] - e10[REF]
        s3 = np.bincount(i3, weights=d3, minlength=len(codes))
        s10 = np.bincount(i10, weights=d10, minlength=len(codes))
        est[m] = (d3.mean(), d10.mean(), d10.mean() - d3.mean())
        reps[m] = s10[draws].sum(1) / C10 - s3[draws].sum(1) / C3

    def summ(b, point):
        p = max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / N_BOOT)
        return dict(estimate=point, lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5), p_unadjusted=min(p, 1.0))

    rows = []
    for m in INTERACTION:
        rows.append(dict(cohort=label, contrast=f"{m}: (k10 − k3) difference from reference",
                         diff_k3=est[m][0], diff_k10=est[m][1], **summ(reps[m], est[m][2])))
    for m in INTERACTION:
        if m != FT:
            rows.append(dict(cohort=label, contrast=f"{FT} interaction − {m} interaction",
                             **summ(reps[FT] - reps[m], est[FT][2] - est[m][2])))
    return pd.DataFrame(rows)


def bonferroni_equivalence():
    """主要比較 6 つについて、98.33% CI（= 2α/6 を両端に割り振った CI）が ±0.1 dB に収まるか"""
    meta, err = load_long(sorted({m for _, a, b in PRIMARY for m in (a, b)}))
    h1 = (meta.h == 1).to_numpy()
    pat = meta.PatID.to_numpy()[h1]
    rows = []
    for cid, a, b in PRIMARY:
        d = err[a][h1] - err[b][h1]
        codes, idx = np.unique(pat, return_inverse=True)
        s = np.bincount(idx, weights=d); c = np.bincount(idx).astype(float)
        draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
        bs = s[draws].sum(1) / c[draws].sum(1)
        lo, hi = np.percentile(bs, 100 * ALPHA_BONF), np.percentile(bs, 100 * (1 - ALPHA_BONF))
        rows.append(dict(id=cid, method=a, comparator=b, diff=d.mean(), lo_bonf=lo, hi_bonf=hi,
                         ci_level=1 - 2 * ALPHA_BONF, equivalent_bonf=bool(lo > -MARGIN and hi < MARGIN)))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_equivalence_bonferroni.csv", index=False)
    print(f"\n=== 同等性（Bonferroni 型 {100 * (1 - 2 * ALPHA_BONF):.2f}% CI） ===")
    print(df.round(3).to_string(index=False))


def ft_vs_ses():
    """fine-tuned Chronos-2 対 指数平滑化（記述的、多重性の調整なし）"""
    meta, err = load_long([FT, SES])
    rows = []
    for h in D.HS:
        r = compare(err, meta, (meta.h == h).to_numpy(), FT, SES); r.update(k="3-10 pooled", h=h); rows.append(r)
    for k in D.KS:
        r = compare(err, meta, ((meta.h == 1) & (meta.k == k)).to_numpy(), FT, SES); r.update(k=k, h=1); rows.append(r)
    df = pd.DataFrame(rows)[["k", "h", "n", "patients", "MAE_method", "MAE_reference", "diff", "lo95", "hi95", "p"]]
    df = df.rename(columns={"MAE_method": "MAE_ft", "MAE_reference": "MAE_ses", "p": "p_unadjusted"})
    df.to_csv(RES / "posthoc_ft_vs_ses.csv", index=False)
    print("\n=== fine-tuned Chronos-2 − 指数平滑化 ===")
    print(df.round(3).to_string(index=False))


def ridge_pooled():
    """Ridge の pooled MAE（h = 1、予測数で重み付け）。原稿の 2.72 dB は k 別 MAE の単純平均だった"""
    names = ["Ridge"] + (["Ridge_expanded"] if (PRED / "k3__Ridge_expanded.npy").exists() else [])
    meta, err = load_long(names)
    h1 = (meta.h == 1).to_numpy()
    df = pd.DataFrame([dict(method=m, pooled_MAE_h1=err[m][h1].mean(), n=int(h1.sum())) for m in names])
    df.to_csv(RES / "posthoc_ridge_pooled.csv", index=False)
    print("\n=== Ridge pooled MAE (h = 1) ===")
    print(df.round(4).to_string(index=False))


def main():
    pd.set_option("display.width", 220)
    eyes10 = fixed_cohort()
    inter = pd.concat([interaction(None, "full"), interaction(eyes10, "fixed")], ignore_index=True)
    inter.to_csv(RES / "posthoc_interaction.csv", index=False)
    print("\n=== Method × k 交互作用（95% CI、患者単位の同時ブートストラップ） ===")
    print(inter.round(3).to_string(index=False))
    bonferroni_equivalence()
    ft_vs_ses()
    ridge_pooled()


if __name__ == "__main__":
    main()
