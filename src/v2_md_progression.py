"""
事後解析（post-hoc）。解析計画 v2 には含まれない（逸脱の記録に追記）。
全点 MAE 以外の臨床寄りの評価：
1. 平均感度（52 点の平均、MD に相当。年齢補正なし）の予測誤差：|予測の 52 点平均 − 実測の 52 点平均|（h = 1、k = 3〜10 まとめ）。
   基準・指数平滑化との差と患者単位ブートストラップの 95% CI。
2. 進行の判別：実測の変化 = 目標の平均感度 − 入力の平均感度（入力 k 回の平均）が閾値以下の眼を「悪化」とし、
   各手法の予測の変化（入力の平均感度 − 予測の平均感度）で判別する。AUC と 95% CI（患者単位ブートストラップ）、
   指数平滑化・基準との AUC 差。閾値は −1 dB と −2 dB。
   基準を「直近 1 回」ではなく「入力の平均」にした理由：直近 1 回を基準にすると、直近が偶然低い眼は目標が上がりやすく
   （平均への回帰）、平均に戻す手法が有利に見える。入力の平均を基準にすると、予測が変わらない手法（過去値の平均）は
   スコアが一定（AUC 0.5）になり、「悪化を予測する」手法だけが評価される。

既存の予測値だけを使う。GPU は不要。
実行：PYTHONPATH=plan1/src python plan1/src/v2_md_progression.py
出力：plan1/results/v2/posthoc_md_error.csv、posthoc_progression_auc.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import v2_data as D
from v2_stats import PRED, RES, REF, N_BOOT, boot

SES = "SES_a0.5"
METHODS = [REF, "Mean", "LOCF", SES, "Mixed", "Ridge", "GRU", "chronos2-multi-ft", "chronos2-multi", "timesfm25-uni", "PLR", "PLR_index"]
THRESHOLDS = (-1.0, -2.0)


def load_h1():
    """h = 1、k = 3〜10 の眼ごとの値を縦に並べる"""
    rows = []; md_pred = {m: [] for m in METHODS}; md_in, md_tgt = [], []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        mm = meta[ok].copy(); mm["k"] = k; rows.append(mm)
        md_in.append(z["hist"][ok].mean(axis=(1, 2)))          # 入力 k 回の 52 点平均
        md_tgt.append(z["tgt"][ok, 0].mean(1))
        for m in METHODS:
            md_pred[m].append(np.load(PRED / f"k{k}__{m}.npy")[ok, 0].mean(1))
    meta = pd.concat(rows, ignore_index=True)
    return meta, {m: np.concatenate(v) for m, v in md_pred.items()}, np.concatenate(md_in), np.concatenate(md_tgt)


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def md_error(meta, pred, tgt):
    err = {m: np.abs(pred[m] - tgt) for m in METHODS}
    pat = meta.PatID.to_numpy()
    rows = []
    for m in METHODS:
        r = dict(method=m, n=len(tgt), MAE_md=err[m].mean())
        for comp, tag in ((REF, "ref"), (SES, "ses")):
            if m != comp:
                b = boot(err[m] - err[comp], pat)
                r.update({f"diff_vs_{tag}": b["diff"], f"lo95_vs_{tag}": b["lo95"], f"hi95_vs_{tag}": b["hi95"]})
        rows.append(r)
    return pd.DataFrame(rows)


def progression(meta, pred, md_in, md_tgt):
    pat = meta.PatID.to_numpy()
    codes, idx = np.unique(pat, return_inverse=True)
    by_pat = [np.where(idx == i)[0] for i in range(len(codes))]
    draws = np.random.default_rng(D.SEED).integers(0, len(codes), size=(N_BOOT, len(codes)))
    samples = [np.concatenate([by_pat[j] for j in d]) for d in draws]
    rows = []
    for thr in THRESHOLDS:
        y = ((md_tgt - md_in) <= thr).astype(int)
        scores = {m: md_in - pred[m] for m in METHODS}          # 大きいほど「悪化」と予測
        point = {m: auc(y, scores[m]) for m in METHODS}
        reps = {m: np.array([auc(y[s], scores[m][s]) for s in samples]) for m in METHODS}
        for m in METHODS:
            r = dict(threshold_db=thr, method=m, n=len(y), n_worse=int(y.sum()), prevalence=y.mean(),
                     AUC=point[m], lo95=np.percentile(reps[m], 2.5), hi95=np.percentile(reps[m], 97.5))
            for comp, tag in ((REF, "ref"), (SES, "ses")):
                if m != comp:
                    d = reps[m] - reps[comp]
                    r.update({f"dAUC_vs_{tag}": point[m] - point[comp], f"dlo95_vs_{tag}": np.percentile(d, 2.5),
                              f"dhi95_vs_{tag}": np.percentile(d, 97.5)})
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    meta, pred, md_in, md_tgt = load_h1()
    e = md_error(meta, pred, md_tgt)
    e.to_csv(RES / "posthoc_md_error.csv", index=False)
    print("=== 平均感度（52 点平均）の予測誤差、h = 1、k = 3〜10 ===")
    print(e.round(3).to_string(index=False))
    p = progression(meta, pred, md_in, md_tgt)
    p.to_csv(RES / "posthoc_progression_auc.csv", index=False)
    for thr in THRESHOLDS:
        print(f"\n=== 悪化の判別（目標 − 入力の平均 ≦ {thr} dB） ===")
        print(p[p.threshold_db == thr].drop(columns="threshold_db").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
