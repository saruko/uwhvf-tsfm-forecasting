"""
事後解析（post-hoc）。解析計画 v2 には含まれない（逸脱の記録に追記済み）。
指数平滑化の α 感度分析。

1. α = 0.1〜0.9（0.1 刻み）の指数平滑化の MAE を、h = 1, 2, 3（k = 3〜10 まとめ）と h = 1 の k 別で求める。
   fine-tuned Chronos-2 と基準（MeanDrift）との差と患者単位ブートストラップの 95% CI を付ける。
2. 学習用群だけで α を選ぶ版：分割ごとに、学習用の窓（k = 3〜10、h = 1）の MAE が最小の α を 0.1〜0.9 から選び、
   評価用群に適用する（評価データでの α の最適化を避ける）。
3. α = 0.5 が保存済みの SES_a0.5 の予測と一致することを検査する。

既存の予測値と学習用の窓だけを使う。GPU は不要。
実行：PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_alpha_sensitivity.py
出力：plan1/results/v2/posthoc_alpha_sensitivity.csv、posthoc_alpha_selected.csv
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_classical import clip
from v2_stats import PRED, RES, REF, load_long, compare

FT = "chronos2-multi-ft"
ALPHAS = [round(a, 1) for a in np.arange(0.1, 0.95, 0.1)]


def ses(hist, a):
    """hist (N, k, 52) → (N, 52)。SES_a0.5 と同じ再帰（初期値は第 1 回）"""
    lvl = hist[:, 0].astype(np.float64).copy()
    for j in range(1, hist.shape[1]):
        lvl = a * hist[:, j] + (1 - a) * lvl
    return lvl


def long_errors(alpha_of_fold):
    """load_long と同じ並びで SES の眼別 MAE を返す。alpha_of_fold: fold → α（全分割で同じなら定数の辞書）"""
    out = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        fold = meta.fold.to_numpy()
        p = np.zeros((len(meta), 52))
        for f in range(D.N_FOLDS):
            ix = fold == f
            p[ix] = ses(z["hist"][ix], alpha_of_fold[f])
        p = clip(p)
        for h in D.HS:
            ok = ~np.isnan(z["tt"][:, h - 1])
            out.append(np.abs(p[ok] - z["tgt"][ok, h - 1]).mean(1))
    return np.concatenate(out)


def check_alpha05():
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz")
        saved = np.load(PRED / f"k{k}__SES_a0.5.npy")[:, 0]
        assert np.allclose(clip(ses(z["hist"], 0.5)), saved, atol=1e-4), f"k={k}: α=0.5 が保存済みの予測と一致しない"
    print("α = 0.5 は保存済みの SES_a0.5 と一致")


def select_alpha_on_train(eyes, folds):
    """分割ごとに、学習用の窓（k = 3〜10、h = 1）の MAE が最小の α を選ぶ"""
    chosen = {}
    for f in range(D.N_FOLDS):
        train_ids = [eid for eid, e in eyes.items() if folds[e["pat"]] != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        tot = {a: 0.0 for a in ALPHAS}; n = 0
        for k in D.KS:
            X, _, Y, _, _ = D.training_windows(eyes, train_ids, k, 1)
            for a in ALPHAS:
                tot[a] += np.abs(clip(ses(X, a)) - Y).mean(1).sum()
            n += len(X)
        chosen[f] = min(ALPHAS, key=lambda a: tot[a])
        print(f"fold {f}: 学習用 MAE 最小の α = {chosen[f]}  " + " ".join(f"{a}:{tot[a]/n:.3f}" for a in ALPHAS))
    return chosen


def main():
    pd.set_option("display.width", 220)
    check_alpha05()
    meta, base = load_long([FT, REF])
    err = dict(base)
    rows = []

    def add(label, e, alpha_note):
        err[label] = e
        for h in D.HS:
            m = (meta.h == h).to_numpy()
            r = compare(err, meta, m, label, FT); r2 = compare(err, meta, m, label, REF)
            rows.append(dict(setting=label, alpha=alpha_note, k="3-10 pooled", h=h, n=r["n"], MAE=r["MAE_method"],
                             diff_vs_ft=r["diff"], lo95_vs_ft=r["lo95"], hi95_vs_ft=r["hi95"],
                             diff_vs_ref=r2["diff"], lo95_vs_ref=r2["lo95"], hi95_vs_ref=r2["hi95"]))
        for k in D.KS:
            m = ((meta.h == 1) & (meta.k == k)).to_numpy()
            r = compare(err, meta, m, label, FT)
            rows.append(dict(setting=label, alpha=alpha_note, k=k, h=1, n=r["n"], MAE=r["MAE_method"],
                             diff_vs_ft=r["diff"], lo95_vs_ft=r["lo95"], hi95_vs_ft=r["hi95"]))

    for a in ALPHAS:
        add(f"SES_a{a}", long_errors({f: a for f in range(D.N_FOLDS)}), a)

    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    chosen = select_alpha_on_train(eyes, folds)
    add("SES_train_selected", long_errors(chosen), "per-fold: " + ",".join(str(chosen[f]) for f in range(D.N_FOLDS)))

    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_alpha_sensitivity.csv", index=False)
    pd.DataFrame([dict(fold=f, alpha=a) for f, a in chosen.items()]).to_csv(RES / "posthoc_alpha_selected.csv", index=False)

    pooled = df[df.k == "3-10 pooled"]
    print("\n=== MAE（k = 3〜10 まとめ） ===")
    print(pooled.pivot(index="setting", columns="h", values="MAE").round(3).to_string())
    print(f"\n(参考) fine-tuned Chronos-2 MAE: " + ", ".join(
        f"h={h}: {err[FT][(meta.h == h).to_numpy()].mean():.3f}" for h in D.HS))
    print("\n=== fine-tuned Chronos-2 との差（SES − FT、正なら FT が良い） h = 1 ===")
    print(pooled[pooled.h == 1][["setting", "diff_vs_ft", "lo95_vs_ft", "hi95_vs_ft"]].round(3).to_string(index=False))
    print("\n=== h = 1 の k 別 MAE ===")
    print(df[(df.h == 1) & (df.k != "3-10 pooled")].pivot(index="setting", columns="k", values="MAE").round(2).to_string())


if __name__ == "__main__":
    main()
