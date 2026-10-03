"""
査読対応の事後解析 (c) の GRU 版（analysis_plan_v2.md の 2026-10-03 の項）。
v2_gru.py と同じ構造・学習条件で、間隔の入力を 0 にし、目標までの時間の代わりに先行きの回数 h を与える。
実行：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_additional_gru.py
出力：plan1/data/processed/v2/preds_blind/k{k}__GRUIdx.npy
"""
import numpy as np
import pandas as pd
import torch

import v2_data as D
import v2_gru as G

BLIND = D.OUT / "preds_blind"


def encode_blind(X, h):
    n, k, _ = X.shape
    x = np.zeros((n, G.KMAX, 53), np.float32)
    x[:, :k, :52] = X / 40.0          # 間隔の入力（52 番目の列）は 0 のまま
    return x, np.full(n, k), np.full(n, float(h), np.float32), X.mean(1)


def windows_blind(eyes, ids):
    parts = []
    for k in D.KS:
        for h in D.HS:
            X, T, Y, TY, P = D.training_windows(eyes, ids, k, h)
            if len(X):
                x, L, dt, m = encode_blind(X, h)
                parts.append((x, L, dt, m, Y - m, P))
    return [np.concatenate(z) for z in zip(*parts)]


def main():
    G.windows = windows_blind  # train_fold が参照する windows を差し替える（学習の他の部分は v2_gru.py のまま）
    BLIND.mkdir(parents=True, exist_ok=True)
    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    preds = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    for f in range(D.N_FOLDS):
        print(f"fold {f}", flush=True)
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        model = G.train_fold(eyes, train_ids, D.SEED + f)
        model.eval()
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            hist, tt = z["hist"][ix], z["tt"][ix]
            for h in D.HS:
                ok = ~np.isnan(tt[:, h - 1])
                if not ok.any():
                    continue
                x, L, dt, m = encode_blind(hist[ok], h)
                with torch.no_grad():
                    r = model(*G.to_t(x, L, dt)).cpu().numpy()
                out = preds[k][ix]
                out[ok, h - 1] = np.clip(m + r, 0, 40)
                preds[k][ix] = out
    for k in D.KS:
        np.save(BLIND / f"k{k}__GRUIdx.npy", preds[k])
        y = samples[k][0]["tgt"][:, 0]
        print(f"k={k} GRUIdx MAE(h=1)={np.nanmean(np.abs(preds[k][:, 0] - y)):.3f}")


if __name__ == "__main__":
    main()
