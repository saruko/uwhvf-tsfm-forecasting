"""
事後解析：長期予測（2〜3 年先・4〜5 年先）のゼロショット基盤モデル推論（方法 A と B）。設計は analysis_plan_v2.md の「逸脱の記録」。
- 方法 A：検査を等間隔とみなし、目標までの検査回数（step_A）だけ先を予測する。
- 方法 B：最後の入力から 0.5 年刻みで過去へ遡る格子へ線形補間し、目標までの時間 / 0.5 年の位置（小数）を線形補間で読む。
  格子が 2 点未満の眼（最初〜最後の入力が 0.5 年未満）は B から除く（予測は NaN）。

前提：v2_longhorizon.py を実行済み。
実行：PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_longhorizon_tsfm.py --model timesfm25-uni
      （Moirai は plan1/.venv_moirai/Scripts/python.exe）
出力：plan1/data/processed/v2/longhorizon/preds/k{k}__{model}_{A|B}.npy（N, 52）と __q.npy（N, 52, 9）
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd

import v2_tsfm as T
from v2_lh_common import OUT, STEP, KS, resample, read_steps

LOG = Path("plan1/results/v2/longhorizon_tsfm_run_log.csv")


def forecast(predict, series, H):
    """series (N, 52, L) → 分位点 (N, H, 52, 9)（並べ替え済み）"""
    T.H = H  # v2_tsfm の各 predict は呼び出し時にこの値を使う
    q = predict(series, None)
    assert not np.isnan(q).any(), "予測に欠損"
    return np.sort(q, axis=-1).transpose(0, 2, 1, 3)


def method_a(predict, hist, meta):
    step = meta.step_A.to_numpy()
    q = forecast(predict, hist.transpose(0, 2, 1), int(step.max()))
    return read_steps(q, step.astype(float)), np.ones(len(hist), bool)


def method_b(predict, hist, ht, meta):
    """格子の長さ L ごとにまとめて推論する（モデルは同じ長さの系列を一度に受け取る）"""
    resampled = [resample(hist[i], ht[i])[0] for i in range(len(hist))]
    L = np.array([len(r) for r in resampled])
    pos = meta.pos_B.to_numpy()
    out = np.full((len(hist), 52, 9), np.nan, np.float32)
    ok = L >= 2
    for l in np.unique(L[ok]):
        ix = np.where(L == l)[0]
        series = np.stack([resampled[i] for i in ix]).transpose(0, 2, 1)   # (n, 52, l)
        q = forecast(predict, series, int(np.ceil(pos[ix].max() - 1e-9)))
        out[ix] = read_steps(q, pos[ix])
    return out, ok


def check_h1(name, k, meta, point_a):
    """step_A = 1 の行は、v2_tsfm.py の h = 1 予測（既存）と同じ入力なので、予測が一致するはず"""
    old_path = T.PRED / f"k{k}__{name}.npy"
    if not old_path.exists():
        return None
    old_meta = pd.read_csv(T.OUT / f"meta_k{k}.csv")
    row = {e: i for i, e in enumerate(old_meta.EyeID)}
    old = np.load(old_path)
    sel = np.where(meta.step_A.to_numpy() == 1)[0]
    diff = np.abs(point_a[sel] - old[[row[e] for e in meta.EyeID.to_numpy()[sel]], 0]).max(1)
    return float(diff.max()), len(sel)


def run(name, ks):
    predict = T.MODELS[name]()
    log = []
    for k in ks:
        z = np.load(OUT / f"samples_k{k}.npz"); meta = pd.read_csv(OUT / f"meta_k{k}.csv")
        hist, ht = z["hist"], z["ht"]
        for method in ("A", "B"):
            t0 = time.time()
            q, ok = method_a(predict, hist, meta) if method == "A" else method_b(predict, hist, ht, meta)
            q = np.clip(q, 0, 40).astype(np.float32)
            point = q[..., 4]
            tag = f"{name}_{method}"
            np.save(OUT / "preds" / f"k{k}__{tag}.npy", point); np.save(OUT / "preds" / f"k{k}__{tag}__q.npy", q)
            mae = np.nanmean(np.abs(point[ok] - z["tgt"][ok]))
            chk = check_h1(name, k, meta, point) if method == "A" else None
            print(f"{tag} k={k}: rows={len(point)} used={int(ok.sum())} MAE={mae:.3f} ({time.time() - t0:.0f}s)"
                  + (f" | h=1 一致検査: 最大差 {chk[0]:.4f} dB ({chk[1]} 行)" if chk else ""), flush=True)
            log.append(dict(model=tag, k=k, rows=len(point), used=int(ok.sum()), MAE=mae, seconds=round(time.time() - t0, 1),
                            h1_max_diff=chk[0] if chk else np.nan))
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    if len(old):
        old = old[~old.model.isin({d["model"] for d in log})]
    pd.concat([old, pd.DataFrame(log)]).to_csv(LOG, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=[m for m in T.MODELS if not m.endswith("-time")])
    ap.add_argument("--k", type=int, nargs="+", default=list(KS))
    a = ap.parse_args()
    run(a.model, a.k)
