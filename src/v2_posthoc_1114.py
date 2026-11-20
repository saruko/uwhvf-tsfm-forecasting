"""
事後解析（analysis_plan_v2.md の逸脱の記録、2026-11-14 の (e)(f)(g)）。記述的、多重性の調整なし。

--firstwindow-fit：(f) リッジ回帰と基準の悪化補正 d を、開始位置 0 の学習用の窓だけで推定して予測する（CPU）。
                    出力：data/processed/v2/preds_posthoc/k*__Ridge-first.npy、k*__MeanDrift-first.npy、
                    results/v2/posthoc_firstwindow_ridge_alphas.csv
--seeds：(e) シードを変えた追加学習 Chronos-2、TimesFM 2.5（5 眼）、GRU の集計。出力：results/v2/posthoc_seeds*.csv
--firstwindow：(f) の集計（GRU-first は v2_gru.py --first-window で作る）。出力：results/v2/posthoc_firstwindow*.csv
--auc：(g) 悪化の判別 AUC の k 別・k 層別の集計。出力：results/v2/posthoc_auc_by_k.csv、posthoc_auc_stratified.csv

実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/src/v2_posthoc_1114.py --auc など
"""
import argparse
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, N_BOOT, boot

PRED_POSTHOC = D.OUT / "preds_posthoc"
SES, CFT, CZS, TFT5, TZS = "SES_a0.5", "chronos2-multi-ft", "chronos2-multi", "timesfm25-uni-ft5", "timesfm25-uni"
N_SEEDS = 5


def pred_path(m, k):
    p = PRED / f"k{k}__{m}.npy"
    return p if p.exists() else PRED_POSTHOC / f"k{k}__{m}.npy"


def load_h1(methods):
    """1 回先、k = 3〜10 を縦に並べる。返り値：meta（k、PatID）、誤差 {m: 52 点の平均絶対誤差}、偏り {m: 52 点の平均（予測 − 実測）}"""
    metas, err, bias = [], {m: [] for m in methods}, {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0]); y = z["tgt"][ok, 0]
        mm = meta[ok].copy(); mm["k"] = k; metas.append(mm)
        for m in methods:
            p = np.load(pred_path(m, k))[ok, 0]
            assert not np.isnan(p).any(), f"{m} k={k} に欠損"
            err[m].append(np.abs(p - y).mean(1)); bias[m].append((p - y).mean(1))
    cat = lambda d: {m: np.concatenate(v) for m, v in d.items()}
    return pd.concat(metas, ignore_index=True), cat(err), cat(bias)


def diff_row(err, meta, mask, a, b, **extra):
    r = boot(err[a][mask] - err[b][mask], meta.PatID.to_numpy()[mask])
    return dict(**extra, method=a, comparator=b, MAE_method=err[a][mask].mean(), MAE_comparator=err[b][mask].mean(),
                diff=r["diff"], lo95=r["lo95"], hi95=r["hi95"], n=r["n"], patients=r["patients"])


# ---------- (f) 開始位置 0 の窓だけで、リッジと悪化補正を推定 ----------
def firstwindow_fit():
    import v2_classical as C
    PRED_POSTHOC.mkdir(exist_ok=True)
    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    train_ids = {f: [eid for eid, ff in eye_fold.items() if ff != f] for f in range(D.N_FOLDS)}
    for f in range(D.N_FOLDS):
        D.assert_disjoint(eyes, train_ids[f], folds, f)
    drift = {f: C.fit_drift(eyes, train_ids[f], first_only=True) for f in range(D.N_FOLDS)}
    print("drift (first windows) mean dB/yr per fold:", [round(float(d.mean()), 3) for d in drift.values()])
    alphas = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        hist, ht, tt = z["hist"], z["ht"], z["tt"]
        tt_f = np.where(np.isnan(tt), ht[:, -1:] + np.arange(1, 4)[None], tt)
        md = np.zeros(z["tgt"].shape, np.float64); rd = np.zeros(z["tgt"].shape, np.float64)
        for f in range(D.N_FOLDS):
            ix = (meta.fold == f).to_numpy()
            md[ix] = hist[ix].mean(1)[:, None, :] + drift[f][None, None, :] * (tt_f[ix] - ht[ix].mean(1, keepdims=True))[:, :, None]
            model, a = C.fit_ridge(eyes, train_ids[f], k, first_only=True)
            alphas.append(dict(k=k, fold=f, alpha=a))
            for h in D.HS:
                rd[ix, h - 1] = hist[ix].mean(1) + model.predict(C.ridge_features(hist[ix], ht[ix], tt_f[ix, h - 1]))
        for name, p in (("MeanDrift-first", md), ("Ridge-first", rd)):
            p = C.clip(p); p[np.isnan(tt)] = np.nan
            np.save(PRED_POSTHOC / f"k{k}__{name}.npy", p)
        y = z["tgt"][:, 0]; ok = ~np.isnan(tt[:, 0])
        print(f"k={k}: MeanDrift-first {np.abs(C.clip(md)[ok, 0] - y[ok]).mean():.3f}  Ridge-first {np.abs(C.clip(rd)[ok, 0] - y[ok]).mean():.3f}", flush=True)
    pd.DataFrame(alphas).to_csv(RES / "posthoc_firstwindow_ridge_alphas.csv", index=False)


# ---------- (e) シード ----------
def seeds():
    fam = lambda base, s: base if s == 0 else f"{base}-s{s}"
    methods = sorted({REF, SES, CZS, TZS} | {fam(b, s) for b in (CFT, TFT5, "GRU") for s in range(N_SEEDS)})
    meta, err, _ = load_h1(methods)
    allrows = np.ones(len(meta), bool)
    rows = []
    for s in range(N_SEEDS):
        c, t, g = fam(CFT, s), fam(TFT5, s), fam("GRU", s)
        for label, a, b in (("C1 Chronos-2 FT vs zero-shot", c, CZS), ("C2 Chronos-2 FT vs reference", c, REF),
                            ("C4 GRU vs reference", g, REF), ("Chronos-2 FT vs SES", c, SES), ("GRU vs SES", g, SES),
                            ("Chronos-2 FT vs GRU", c, g), ("TimesFM 2.5 FT5 vs zero-shot", t, TZS),
                            ("TimesFM 2.5 FT5 vs reference", t, REF), ("TimesFM 2.5 FT5 vs SES", t, SES),
                            ("TimesFM 2.5 FT5 vs Chronos-2 FT", t, c)):
            rows.append(diff_row(err, meta, allrows, a, b, seed_index=s, comparison=label))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_seeds.csv", index=False)
    s0 = df[df.seed_index == 0].set_index("comparison")
    side = lambda r, ref: (r.hi95 < 0) if ref.hi95 < 0 else (r.lo95 > 0) if ref.lo95 > 0 else (r.lo95 <= 0 <= r.hi95)
    summ = []
    for label, g in df.groupby("comparison", sort=False):
        ref = s0.loc[label]
        summ.append(dict(comparison=label, MAE_method_mean=g.MAE_method.mean(), MAE_method_min=g.MAE_method.min(),
                         MAE_method_max=g.MAE_method.max(), diff_seed0=ref["diff"], diff_mean=g["diff"].mean(),
                         diff_min=g["diff"].min(), diff_max=g["diff"].max(),
                         ci_same_side_as_seed0=int(sum(side(r, ref) for r in g.itertuples())), n_seeds=len(g)))
    summ = pd.DataFrame(summ)
    summ.to_csv(RES / "posthoc_seeds_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string(index=False))


# ---------- (f) 集計 ----------
def firstwindow():
    methods = [REF, "MeanDrift-first", "Ridge", "Ridge-first", "GRU", "GRU-first", CFT, SES]
    meta, err, bias = load_h1(methods)
    pairs = [("Ridge-first", "Ridge"), ("GRU-first", "GRU"), ("MeanDrift-first", REF), ("Ridge-first", REF),
             ("GRU-first", REF), (CFT, "Ridge-first"), (CFT, "GRU-first"), (CFT, "Ridge"), (CFT, "GRU")]
    rows = []
    for k in ["3-10 pooled"] + D.KS:
        mask = np.ones(len(meta), bool) if k == "3-10 pooled" else (meta.k == k).to_numpy()
        for a, b in pairs:
            rows.append(diff_row(err, meta, mask, a, b, k=k))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_firstwindow.csv", index=False)
    b = pd.DataFrame([dict(k=k, **{m: bias[m][(meta.k == k).to_numpy()].mean() for m in methods}) for k in D.KS])
    b.to_csv(RES / "posthoc_firstwindow_bias.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[df.k == "3-10 pooled"].round(3).to_string(index=False))
    print(df[df.k != "3-10 pooled"].pivot(index="k", columns=["method", "comparator"], values="diff").round(3).to_string())
    print("\n符号つきの偏り（予測 − 実測、dB）"); print(b.round(2).to_string(index=False))


# ---------- (g) AUC ----------
def auc_counts(y, s):
    """AUC と、悪化例 × 非悪化例の組の数"""
    from scipy.stats import rankdata
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan, 0
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0), n1 * n0


def auc_stratified(y, s, k):
    """同じ k の中の組だけで数えた AUC（k ごとの AUC を組の数で重み付けした平均）"""
    a, w = zip(*(auc_counts(y[k == v], s[k == v]) for v in np.unique(k)))
    a, w = np.array(a, float), np.array(w, float)
    ok = w > 0
    return (a[ok] * w[ok]).sum() / w[ok].sum()


def auc_tables():
    import v2_md_progression as MP
    meta, pred, md_in, md_tgt = MP.load_h1()
    kk = meta.k.to_numpy(); pat = meta.PatID.to_numpy()
    codes, idx = np.unique(pat, return_inverse=True)
    by_pat = [np.where(idx == i)[0] for i in range(len(codes))]
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
    samples = [np.concatenate([by_pat[j] for j in d]) for d in draws]
    old = pd.read_csv(RES / "posthoc_progression_auc.csv")
    rows_k, rows_s = [], []
    for thr in MP.THRESHOLDS:
        y = ((md_tgt - md_in) <= thr).astype(int)
        scores = {m: md_in - pred[m] for m in MP.METHODS}
        # 点推定
        per_k = {m: {v: auc_counts(y[kk == v], scores[m][kk == v]) for v in D.KS} for m in MP.METHODS}
        strat = {m: auc_stratified(y, scores[m], kk) for m in MP.METHODS}
        pooled = {m: MP.auc(y, scores[m]) for m in MP.METHODS}
        for m in MP.METHODS:
            o = old[(old.threshold_db == thr) & (old.method == m)].AUC.item()
            # Mean のスコアは理論上 0（入力の平均 − 予測＝入力の平均）で、float32 の丸めの差だけが順位を決める。
            # 環境の版によって丸めが変わり、10^-7 程度ずれる
            assert abs(o - pooled[m]) < 1e-6, (thr, m, o, pooled[m])
        # ブートストラップ（患者単位。k 別は、再抽出した患者のうちその k に入る行）
        bk = {m: np.zeros((N_BOOT, len(D.KS))) for m in MP.METHODS}
        bs = {m: np.zeros(N_BOOT) for m in MP.METHODS}
        for i, sidx in enumerate(samples):
            ys, ks = y[sidx], kk[sidx]
            for m in MP.METHODS:
                ss = scores[m][sidx]
                a, w = zip(*(auc_counts(ys[ks == v], ss[ks == v]) for v in D.KS))
                a, w = np.array(a, float), np.array(w, float)
                bk[m][i] = a; ok = w > 0
                bs[m][i] = (a[ok] * w[ok]).sum() / w[ok].sum()
        for m in MP.METHODS:
            for j, v in enumerate(D.KS):
                yk = y[kk == v]
                rows_k.append(dict(threshold_db=thr, k=v, method=m, n=len(yk), n_worse=int(yk.sum()), prevalence=yk.mean(),
                                   AUC=per_k[m][v][0], lo95=np.nanpercentile(bk[m][:, j], 2.5), hi95=np.nanpercentile(bk[m][:, j], 97.5)))
            r = dict(threshold_db=thr, method=m, n=len(y), AUC_pooled=pooled[m], AUC_k_only_pooled=MP.auc(y, kk.astype(float)),
                     AUC_stratified=strat[m], lo95=np.percentile(bs[m], 2.5), hi95=np.percentile(bs[m], 97.5))
            for comp, tag in ((MP.SES, "ses"), (MP.REF, "ref")):
                if m != comp:
                    d = bs[m] - bs[comp]
                    r.update({f"dAUC_vs_{tag}": strat[m] - strat[comp], f"dlo95_vs_{tag}": np.percentile(d, 2.5),
                              f"dhi95_vs_{tag}": np.percentile(d, 97.5)})
            rows_s.append(r)
        print(f"threshold {thr}: done", flush=True)
    pk, ps = pd.DataFrame(rows_k), pd.DataFrame(rows_s)
    pk.to_csv(RES / "posthoc_auc_by_k.csv", index=False); ps.to_csv(RES / "posthoc_auc_stratified.csv", index=False)
    pd.set_option("display.width", 250)
    print(ps.round(3).to_string(index=False))
    for thr in MP.THRESHOLDS:
        print(f"\nk 別 AUC（閾値 {thr} dB）")
        print(pk[pk.threshold_db == thr].pivot(index="method", columns="k", values="AUC").round(3).to_string())
        print(pk[(pk.threshold_db == thr) & (pk.method == MP.REF)][["k", "n", "prevalence"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--firstwindow-fit", action="store_true")
    g.add_argument("--seeds", action="store_true")
    g.add_argument("--firstwindow", action="store_true")
    g.add_argument("--auc", action="store_true")
    a = ap.parse_args()
    if a.firstwindow_fit:
        firstwindow_fit()
    elif a.seeds:
        seeds()
    elif a.firstwindow:
        firstwindow()
    else:
        auc_tables()
