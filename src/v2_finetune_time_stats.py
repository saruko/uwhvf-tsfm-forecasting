"""
探索的解析 (o)（analysis_plan_v2.md の逸脱の記録、2026-11-14 21:41）の集計：検査時刻を共変量にして追加学習した Chronos-2
（chronos2-multi-time-ft）を、追加学習した Chronos-2（時刻なし）、ゼロショットの時間共変量版、指数平滑、基準と比べる。
1〜3 回先（k まとめ）、1 回先の k 別、目標までの時間の 3 区分（1〜3 回先まとめ、図 3 と同じ）、MTD の傾きの 3 層（(m2) と同じ。1 回先）。
80% 区間（分位点 0.1〜0.9、校正なし）の被覆率と幅（1 回先）。
出力：results/v2/posthoc_ft_time.csv、posthoc_ft_time_intervals.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_finetune_time_stats.py
"""
import numpy as np
import pandas as pd

import v2_data as D
import v2_strata as S
from v2_stats import boot, REF, RES

NEW = "chronos2-multi-time-ft"
COMPARATORS = ["chronos2-multi-ft", "chronos2-multi-time", "SES_a0.5", REF]
YEAR_BINS = [-np.inf, 1.5, 2.5, np.inf]
YEAR_LABELS = ["<1.5 y", "1.5-2.5 y", ">=2.5 y"]


def load(h):
    metas, err, P, Q, Y = [], {}, {}, {}, []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, h - 1])
        y = z["tgt"][ok, h - 1]; Y.append(y)
        mm = meta[ok].copy(); mm["k"] = k; mm["dt"] = (z["tt"][ok, h - 1] - z["ht"][ok, -1]); metas.append(mm)
        for m in [NEW] + COMPARATORS:
            p = np.load(S.pred_path(m, k))[ok, h - 1]
            assert not np.isnan(p).any(), (m, k, h)
            err.setdefault(m, []).append(np.abs(p - y).mean(1))
            if h == 1 and m in (NEW, "chronos2-multi-ft", "chronos2-multi-time"):
                q = np.load(str(S.pred_path(m, k)).replace(".npy", "__q.npy"))[ok, 0]
                Q.setdefault(m, []).append(q)
    meta = pd.concat(metas, ignore_index=True)
    return meta, {m: np.concatenate(v) for m, v in err.items()}, {m: np.concatenate(v) for m, v in Q.items()}, np.concatenate(Y)


def compare(rows, label, mask, err, pat):
    for b in COMPARATORS:
        r = boot(err[NEW][mask] - err[b][mask], pat[mask])
        rows.append(dict(group=label, comparator=b, n=int(mask.sum()), MAE_new=err[NEW][mask].mean(),
                         MAE_comparator=err[b][mask].mean(), diff=r["diff"], lo95=r["lo95"], hi95=r["hi95"]))


def main():
    rows = []
    # 1〜3 回先、k まとめ。1 回先は k 別と傾きの層も
    for h in D.HS:
        meta, err, Q, y = load(h)
        pat = meta.PatID.to_numpy()
        compare(rows, f"h{h}, k pooled", np.ones(len(meta), bool), err, pat)
        if h == 1:
            for k in D.KS:
                compare(rows, f"h1, k={k}", (meta.k == k).to_numpy(), err, pat)
            _, fc, *_ = S.load()
            assert len(fc) == len(meta) and (fc.EyeID.to_numpy() == meta.EyeID.to_numpy()).all()
            st = pd.cut(fc.slope_excl_target, S.SLOPE_BINS, labels=S.SLOPE_LABELS, right=False).astype(str).to_numpy()
            for s in S.SLOPE_LABELS:
                compare(rows, f"h1, MTD slope {s}", st == s, err, pat)
            iv = []
            for m, q in Q.items():
                lo, hi = q[..., 0], q[..., 8]
                iv.append(dict(method=m, coverage80=((y >= lo) & (y <= hi)).mean(), width80=(hi - lo).mean()))
            pd.DataFrame(iv).to_csv(RES / "posthoc_ft_time_intervals.csv", index=False)
            print(pd.DataFrame(iv).round(3).to_string())
    # 目標までの時間の 3 区分（1〜3 回先まとめ）
    metas, errs = [], {m: [] for m in [NEW] + COMPARATORS}
    for h in D.HS:
        meta, err, _, _ = load(h)
        metas.append(meta)
        for m in errs:
            errs[m].append(err[m])
    meta = pd.concat(metas, ignore_index=True); err = {m: np.concatenate(v) for m, v in errs.items()}
    yb = pd.cut(meta.dt, YEAR_BINS, labels=YEAR_LABELS, right=False).astype(str).to_numpy()
    for g in YEAR_LABELS:
        compare(rows, f"h1-3, time to target {g}", yb == g, err, meta.PatID.to_numpy())
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_ft_time.csv", index=False)
    pd.set_option("display.width", 250)
    df["txt"] = df.apply(lambda r: f"{r.MAE_new:.3f} vs {r.MAE_comparator:.3f}: {r['diff']:+.3f} ({r.lo95:+.3f}, {r.hi95:+.3f})", axis=1)
    print(df[["group", "comparator", "n", "txt"]].to_string())


if __name__ == "__main__":
    main()
