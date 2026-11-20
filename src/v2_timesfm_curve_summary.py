"""
事後解析 (j)（analysis_plan_v2.md の逸脱の記録、2026-11-14 12:59）の集計：TimesFM 2.5 の全層の追加学習の経過。
v2_timesfm_ft_curve.py の予測（5 眼/step と 256 眼/step、ステップ 20〜1000）を、1 回先（k = 3〜10 まとめ）で
基準、指数平滑、ゼロショットの TimesFM 2.5 と比べる。80% 予測区間（分位点 0.1〜0.9、校正なし）の被覆率と幅も出す。
ステップ 1000 の予測と、主解析の予測（timesfm25-uni-ft / -ft5）との MAE の差も出す（再現の確認）。
出力：results/v2/posthoc_timesfm_curve.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_timesfm_curve_summary.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import boot, REF, RES

PRED, POST = D.OUT / "preds", D.OUT / "preds_posthoc"
CHECKPOINTS = (20, 50, 100, 200, 500, 1000)
COMPARATORS = [REF, "SES_a0.5", "timesfm25-uni"]


def load():
    y, pat, P, lo, hi = [], [], {}, {}, {}
    names = [f"timesfm25-uni-ft{E}-c{c}" for E in (5, 256) for c in CHECKPOINTS]
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, 0])
        y.append(z["tgt"][ok, 0]); pat.append(meta.PatID.to_numpy()[ok])
        for m in COMPARATORS + ["timesfm25-uni-ft", "timesfm25-uni-ft5"]:
            P.setdefault(m, []).append(np.load(PRED / f"k{k}__{m}.npy")[ok, 0])
        for m in names:
            P.setdefault(m, []).append(np.load(POST / f"k{k}__{m}.npy")[ok, 0])
            q = np.load(POST / f"k{k}__{m}__q.npy")[ok, 0]
            lo.setdefault(m, []).append(q[..., 0]); hi.setdefault(m, []).append(q[..., 8])
    cat = lambda d: {m: np.concatenate(v) for m, v in d.items()}
    return np.concatenate(y), np.concatenate(pat), cat(P), cat(lo), cat(hi), names


def main():
    y, pat, P, lo, hi, names = load()
    err = {m: np.abs(p - y).mean(1) for m, p in P.items()}
    for m, p in P.items():
        assert not np.isnan(p).any(), m
    rows = []
    for m in names:
        E, c = m.split("-ft")[1].split("-c")
        r = dict(eyes_per_step=int(E), step=int(c), eye_passes=int(E) * int(c), MAE=err[m].mean(),
                 coverage80=((y >= lo[m]) & (y <= hi[m])).mean(), width80=(hi[m] - lo[m]).mean())
        for b in COMPARATORS:
            d = boot(err[m] - err[b], pat)
            r.update({f"vs_{b}": d["diff"], f"vs_{b}_lo95": d["lo95"], f"vs_{b}_hi95": d["hi95"]})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_timesfm_curve.csv", index=False)
    pd.set_option("display.width", 250)
    print("n forecasts", len(y), "MAE:", {b: round(err[b].mean(), 3) for b in COMPARATORS + ["timesfm25-uni-ft", "timesfm25-uni-ft5"]})
    print(df.round(3).to_string())
    for E, old in ((5, "timesfm25-uni-ft5"), (256, "timesfm25-uni-ft")):
        d = boot(err[f"timesfm25-uni-ft{E}-c1000"] - err[old], pat)
        print(f"再現 {E}: MAE {err[f'timesfm25-uni-ft{E}-c1000'].mean():.4f} vs {err[old].mean():.4f}, 差 {d['diff']:+.4f} "
              f"({d['lo95']:+.4f}, {d['hi95']:+.4f})")


if __name__ == "__main__":
    main()
