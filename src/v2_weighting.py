"""
探索的解析 (w)：眼ごと・患者ごとに等しい重みをつけた 1 回先の MAE（analysis_plan_v2.md の 2026-11-24 の項）。
保存済みの予測（data/processed/v2/preds/）だけを使う。記述的で、検定による判定はしない。

実行（リポジトリ直下）：PYTHONPATH=plan1/src $USERPROFILE/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_weighting.py
出力：plan1/results/v2/posthoc_weighting.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

import v2_data as D
import v2_stats as S

RES = Path("plan1/results/v2")
ZS = ["chronos-bolt-tiny", "chronos-bolt-base", "chronos2-uni", "chronos2-multi", "chronos2-multi-time",
      "timesfm25-uni", "timesfm3-uni", "timesfm3-multi", "moirai2-small-uni"]
SES = "SES_a0.5"


def load():
    """1 回先、k = 3〜10 の全予測。返り値：meta（EyeID, PatID, k）と {手法: 予測ごとの 52 点 MAE}"""
    methods = sorted({m for _, a, b in S.PRIMARY for m in (a, b)} | set(ZS) | {SES})
    metas, err = [], {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        mm = meta.loc[ok, ["EyeID", "PatID"]].copy(); mm["k"] = k; metas.append(mm)
        for m in methods:
            e = np.abs(np.load(S.PRED / f"k{k}__{m}.npy")[ok, 0] - z["tgt"][ok, 0]).mean(1)
            assert not np.isnan(e).any(), (m, k)
            err[m].append(e)
    return pd.concat(metas, ignore_index=True), {m: np.concatenate(v) for m, v in err.items()}


def weighted(diff, meta, level, seed=D.SEED):
    """level='eye'：眼ごとに平均して眼を等重み。level='patient'：患者ごとに平均して患者を等重み。
    患者単位ブートストラップ（主解析と同じ乱数で患者を再抽出）。"""
    df = pd.DataFrame({"d": diff, "eye": meta.EyeID.to_numpy(), "pat": meta.PatID.to_numpy()})
    unit = df.groupby("eye" if level == "eye" else "pat").agg(d=("d", "mean"), pat=("pat", "first"))
    codes, idx = np.unique(unit.pat.to_numpy(), return_inverse=True)
    s = np.bincount(idx, weights=unit.d.to_numpy()); c = np.bincount(idx).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), size=(S.N_BOOT, len(codes)))
    b = s[draws].sum(1) / c[draws].sum(1)
    return dict(diff=float(unit.d.mean()), lo95=np.percentile(b, 2.5), hi95=np.percentile(b, 97.5),
                lo90=np.percentile(b, 5), hi90=np.percentile(b, 95), units=len(unit), patients=len(codes))


def main():
    meta, err = load()
    pairs = [(cid, a, b) for cid, a, b in S.PRIMARY] + [("FT-SES", "chronos2-multi-ft", SES)]
    pairs += [("ZS-ref", m, S.REF) for m in ZS] + [("ZS-SES", m, SES) for m in ZS]
    rows = []
    for cid, a, b in pairs:
        for level in ("forecast", "eye", "patient"):
            d = err[a] - err[b]
            if level == "forecast":
                r = S.boot(d, meta.PatID.to_numpy()); r = {k: r[k] for k in ("diff", "lo95", "hi95", "lo90", "hi90")}
                r.update(units=len(d), patients=meta.PatID.nunique())
            else:
                r = weighted(d, meta, level)
            if level == "forecast":
                ma, mb = err[a].mean(), err[b].mean()
            else:
                key = "EyeID" if level == "eye" else "PatID"
                g = pd.DataFrame({"a": err[a], "b": err[b], "u": meta[key].to_numpy()}).groupby("u").mean()
                ma, mb = g.a.mean(), g.b.mean()
            r.update(id=cid, method=a, comparator=b, weighting=level, MAE_method=ma, MAE_comparator=mb,
                     within_0_1=bool(r["lo90"] > -S.MARGIN and r["hi90"] < S.MARGIN),
                     ci95_excludes_0=bool(r["hi95"] < 0 or r["lo95"] > 0))
            rows.append(r)
    out = pd.DataFrame(rows)[["id", "method", "comparator", "weighting", "units", "patients", "MAE_method", "MAE_comparator",
                              "diff", "lo95", "hi95", "lo90", "hi90", "ci95_excludes_0", "within_0_1"]]
    out.to_csv(RES / "posthoc_weighting.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
