"""
事後解析 (k)(l)（analysis_plan_v2.md の逸脱の記録、2026-11-14 12:59）の比較：Wen らの CascadeNet-5（wen-cascadenet5）と
調整した GRU（GRU-tuned）を、基準、指数平滑、GRU、追加学習した Chronos-2 と比べる。1〜3 回先（k まとめ）と、1 回先の k 別。
出力：results/v2/posthoc_models.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_posthoc_models.py
"""
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import boot, REF, RES

PRED, PRED_POSTHOC = D.OUT / "preds", D.OUT / "preds_posthoc"
NEW = ["wen-cascadenet5", "GRU-tuned"]
COMPARATORS = [REF, "SES_a0.5", "GRU", "chronos2-multi-ft"]


def pred_path(m, k):
    p = PRED / f"k{k}__{m}.npy"
    return p if p.exists() else PRED_POSTHOC / f"k{k}__{m}.npy"


def load(h, methods):
    metas, err = [], {m: [] for m in methods}
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, h - 1]); y = z["tgt"][ok, h - 1]
        mm = meta[ok].copy(); mm["k"] = k; metas.append(mm)
        for m in methods:
            p = np.load(pred_path(m, k))[ok, h - 1]
            assert not np.isnan(p).any(), (m, k, h)
            err[m].append(np.abs(p - y).mean(1))
    return pd.concat(metas, ignore_index=True), {m: np.concatenate(v) for m, v in err.items()}


def main():
    new = [m for m in NEW if pred_path(m, 3).exists()]
    methods = new + COMPARATORS
    rows = []
    for h in D.HS:
        meta, err = load(h, methods)
        pat = meta.PatID.to_numpy()
        groups = [("3-10 pooled", np.ones(len(meta), bool))] + ([(str(k), (meta.k == k).to_numpy()) for k in D.KS] if h == 1 else [])
        for kk, mask in groups:
            pairs = [(a, b) for a in new for b in COMPARATORS] + ([("GRU-tuned", "wen-cascadenet5")] if len(new) == 2 else [])
            for a, b in pairs:
                r = boot(err[a][mask] - err[b][mask], pat[mask])
                rows.append(dict(h=h, k=kk, method=a, comparator=b, n=int(mask.sum()), MAE_method=err[a][mask].mean(),
                                 MAE_comparator=err[b][mask].mean(), diff=r["diff"], lo95=r["lo95"], hi95=r["hi95"]))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "posthoc_models.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.assign(txt=df.apply(lambda r: f"{r.MAE_method:.3f} vs {r.MAE_comparator:.3f}: {r['diff']:+.3f} ({r.lo95:+.3f}, {r.hi95:+.3f})", axis=1))
          [["h", "k", "method", "comparator", "n", "txt"]].to_string())


if __name__ == "__main__":
    main()
