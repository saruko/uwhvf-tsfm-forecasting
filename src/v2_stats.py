"""
解析計画 v2 の 4〜5 章：主要比較（6 つ、Holm 補正、同等性マージン ±0.1 dB）と副次評価項目。
出力：plan1/results/v2/*.csv
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import v2_data as D

PRED = D.OUT / "preds"
RES = Path("plan1/results/v2")
MARGIN = 0.1
N_BOOT = 2000
REF = json.load(open(RES / "reference_selection.json"))["reference"]
PRIMARY = [
    ("C1", "chronos2-multi-ft", "chronos2-multi"),
    ("C2", "chronos2-multi-ft", REF),
    ("C3", "Ridge", REF),
    ("C4", "GRU", REF),
    ("C5", "Mixed", REF),
    ("C6", "timesfm25-uni", REF),
]
YEAR_BINS = [0, 1.5, 2.5, np.inf]
YEAR_LABELS = ["<1.5 y", "1.5-2.5 y", ">=2.5 y"]


def methods_available():
    names = {p.stem.split("__")[1] for p in PRED.glob("k3__*.npy") if not p.stem.endswith("__q")}
    return sorted(n for n in names if all((PRED / f"k{k}__{n}.npy").exists() for k in D.KS))


def load_long(methods):
    """全 (k, h) の評価サンプルを縦に並べる。返り値：meta (DataFrame)、err {method: サンプル MAE}、pred/target は平滑化用に保持"""
    rows, err, raw = [], {m: [] for m in methods}, {m: [] for m in methods}
    tgts = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        P = {m: np.load(PRED / f"k{k}__{m}.npy") for m in methods}
        for h in D.HS:
            ok = ~np.isnan(z["tt"][:, h - 1])
            mm = meta[ok].copy()
            mm["k"], mm["h"] = k, h
            mm["lead"] = z["tt"][ok, h - 1] - z["ht"][ok, -1]
            mm["row"] = np.where(ok)[0]
            rows.append(mm)
            for m in methods:
                e = np.abs(P[m][ok, h - 1] - z["tgt"][ok, h - 1]).mean(1)
                assert not np.isnan(e).any(), f"{m} k={k} h={h} に欠損"
                err[m].append(e)
    meta = pd.concat(rows, ignore_index=True)
    meta["year_bin"] = pd.cut(meta["lead"], YEAR_BINS, right=False, labels=YEAR_LABELS).astype(str)
    return meta, {m: np.concatenate(v) for m, v in err.items()}


def boot(diff, pat, seed=D.SEED):
    """患者単位ブートストラップ：平均差、95%CI、90%CI、両側 p"""
    codes, idx = np.unique(pat, return_inverse=True)
    s = np.bincount(idx, weights=diff); c = np.bincount(idx).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(N_BOOT, len(codes)))
    b = s[draws].sum(1) / c[draws].sum(1)
    p = max(2 * min((b <= 0).mean(), (b >= 0).mean()), 1 / N_BOOT)
    return dict(diff=diff.mean(), lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5),
                lo90=np.percentile(b, 5), hi90=np.percentile(b, 95), p=min(p, 1.0), n=len(diff), patients=len(codes))


def compare(err, meta, mask, a, b):
    r = boot(err[a][mask] - err[b][mask], meta.PatID.to_numpy()[mask])
    r.update(method=a, reference=b, MAE_method=err[a][mask].mean(), MAE_reference=err[b][mask].mean())
    return r


def decide(r):
    eq = r["lo90"] > -MARGIN and r["hi90"] < MARGIN
    sig = r["p_holm"] < 0.05
    parts = []
    if sig:
        parts.append("superior" if r["diff"] < 0 else "inferior")
    if eq:
        parts.append("equivalent (within ±0.1 dB)")
    return " and ".join(parts) if parts else "inconclusive"


def noise_floor():
    eyes = D.load_eyes()
    d, pats = [], []
    for e in eyes.values():
        gaps = np.diff(e["times"])
        for j in np.where(gaps <= 0.25)[0]:
            d.append(np.abs(e["sens"][j + 1] - e["sens"][j]).mean()); pats.append(e["pat"])
    d, pats = np.array(d), np.array(pats)
    r = boot(d / np.sqrt(2), pats)
    return dict(pairs=len(d), patients=len(set(pats)), pair_MAE=d.mean(), floor=r["diff"], floor_lo95=r["lo95"], floor_hi95=r["hi95"])


def main():
    methods = methods_available()
    print("methods:", methods)
    meta, err = load_long(methods)
    h1 = (meta.h == 1).to_numpy()

    # ---- 主要比較
    prim = []
    for cid, a, b in PRIMARY:
        if a in err and b in err:
            r = compare(err, meta, h1, a, b); r["id"] = cid; prim.append(r)
        else:
            print(f"!! {cid}: {a} または {b} の予測がない")
    prim = pd.DataFrame(prim)
    prim["p_holm"] = multipletests(prim.p, method="holm")[1]
    prim["decision"] = prim.apply(decide, axis=1)
    prim.to_csv(RES / "primary_comparisons.csv", index=False)

    # ---- 全手法の主要評価項目（h = 1、k まとめ）
    allm = pd.DataFrame([compare(err, meta, h1, m, REF) for m in methods if m != REF])
    allm.to_csv(RES / "all_methods_h1_vs_reference.csv", index=False)
    mae_h1 = pd.Series({m: err[m][h1].mean() for m in methods}).sort_values()

    # ---- 副次 1：(k, h) ごと
    cells = []
    for (k, h), g in meta.groupby(["k", "h"]):
        mk = ((meta.k == k) & (meta.h == h)).to_numpy()
        for m in methods:
            r = compare(err, meta, mk, m, REF) if m != REF else dict(method=m, reference=REF, MAE_method=err[m][mk].mean(), n=int(mk.sum()))
            r.update(k=k, h=h); cells.append(r)
    pd.DataFrame(cells).to_csv(RES / "cells_k_h.csv", index=False)

    # ---- 副次 2：年数別（全 k, h）、副次 7：重症度別（h = 1）
    strata = []
    for col, base in (("year_bin", np.ones(len(meta), bool)), ("severity", h1)):
        for g in sorted(meta[col].unique()):
            mk = base & (meta[col] == g).to_numpy()
            if mk.sum() < 100:
                continue
            for m in methods:
                if m == REF:
                    continue
                r = compare(err, meta, mk, m, REF); r.update(stratum=col, group=g); strata.append(r)
    pd.DataFrame(strata).to_csv(RES / "strata_vs_reference.csv", index=False)

    # ---- 副次 3：平滑化した目標（k+1 と k+2 の平均、h = 1 と 2 の予測の平均）
    sm = []
    smooth_err = {m: [] for m in methods}; sm_pat = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); mt = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 1])
        y = z["tgt"][ok, :2].mean(1)
        for m in methods:
            p = np.load(PRED / f"k{k}__{m}.npy")[ok, :2].mean(1)
            smooth_err[m].append(np.abs(p - y).mean(1))
        sm_pat.append(mt.PatID.to_numpy()[ok])
    smooth_err = {m: np.concatenate(v) for m, v in smooth_err.items()}; sm_pat = np.concatenate(sm_pat)
    for m in methods:
        r = boot(smooth_err[m] - smooth_err[REF], sm_pat) if m != REF else dict(diff=0.0, n=len(sm_pat))
        r.update(method=m, MAE_smoothed=smooth_err[m].mean()); sm.append(r)
    pd.DataFrame(sm).to_csv(RES / "smoothed_target.csv", index=False)

    # ---- 副次 4：ノイズの床
    nf = noise_floor()
    pd.DataFrame([nf]).to_csv(RES / "noise_floor.csv", index=False)

    # ---- 副次 5：検査間隔の感度分析
    sens = []
    reg = h1 & meta.regular.to_numpy()
    for m in methods:
        if m != REF:
            r = compare(err, meta, reg, m, REF); r.update(analysis="regular intervals (h=1)"); sens.append(r)
    for a, b, lab in (("PLR_index", "PLR", "PLR by test index vs by time"),
                      ("chronos2-multi-time", "chronos2-multi", "Chronos-2 with vs without time covariate")):
        if a in err and b in err:
            for h in D.HS:
                r = compare(err, meta, (meta.h == h).to_numpy(), a, b); r.update(analysis=f"{lab} (h={h})"); sens.append(r)
    pd.DataFrame(sens).to_csv(RES / "interval_sensitivity.csv", index=False)

    # ---- 副次 6：予測区間の被覆率
    cov = []
    for m in methods:
        if not (PRED / f"k3__{m}__q.npy").exists():
            continue
        for h in D.HS:
            inside80, inside40, n = 0.0, 0.0, 0
            for k in D.KS:
                z = np.load(D.OUT / f"samples_k{k}.npz"); q = np.load(PRED / f"k{k}__{m}__q.npy")
                ok = ~np.isnan(z["tt"][:, h - 1]); y = z["tgt"][ok, h - 1]; qq = q[ok, h - 1]
                inside80 += ((y >= qq[..., 0]) & (y <= qq[..., 8])).sum(); inside40 += ((y >= qq[..., 2]) & (y <= qq[..., 6])).sum(); n += y.size
            cov.append(dict(method=m, h=h, cover_80=inside80 / n, cover_40=inside40 / n))
    pd.DataFrame(cov).to_csv(RES / "interval_coverage.csv", index=False)

    # ---- 表 1 用
    t1 = []
    for k in D.KS:
        mt = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        t1.append(dict(k=k, eyes=len(mt), patients=mt.PatID.nunique(), age_median=mt.age.median(),
                       age_q1=mt.age.quantile(.25), age_q3=mt.age.quantile(.75),
                       female_pct=100 * (mt.drop_duplicates("PatID").sex == "F").mean(),
                       sex_unknown_pct=100 * (mt.drop_duplicates("PatID").sex == "unknown").mean(),
                       mtd_median=mt.base_mtd.median(), mtd_q1=mt.base_mtd.quantile(.25), mtd_q3=mt.base_mtd.quantile(.75),
                       early=(mt.severity == "early").sum(), moderate=(mt.severity == "moderate").sum(), advanced=(mt.severity == "advanced").sum()))
    pd.DataFrame(t1).to_csv(RES / "table1_v2.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"\nReference = {REF}")
    print("\n=== Primary (h = 1, k = 3-10 pooled) ===")
    print(prim[["id", "method", "reference", "MAE_method", "MAE_reference", "diff", "lo95", "hi95", "lo90", "hi90", "p_holm", "decision"]].round(4).to_string(index=False))
    print("\n=== MAE h = 1, pooled ===\n" + mae_h1.round(3).to_string())
    print("\n=== Noise floor ===\n", {k_: round(v, 3) if isinstance(v, float) else v for k_, v in nf.items()})


if __name__ == "__main__":
    main()
