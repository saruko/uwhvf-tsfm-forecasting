"""
解析計画 v2 の 3.3（GRU）。分割ごとに 1 モデル（全 k, h 共通）を学習用群の窓で学習し、評価用群を予測する。
実行：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_gru.py
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

import v2_data as D

PRED = D.OUT / "preds"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
KMAX = max(D.KS)


class GRUForecaster(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(53, hidden, batch_first=True)
        self.head = nn.Linear(hidden + 1, 52)

    def forward(self, x, lengths, dt):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.head(torch.cat([h[-1], dt[:, None]], 1))


def encode(X, T, TY):
    """窓 → (入力 (n, KMAX, 53), 長さ, 目標までの時間, 入力の平均)"""
    n, k, _ = X.shape
    x = np.zeros((n, KMAX, 53), np.float32)
    x[:, :k, :52] = X / 40.0
    gaps = np.diff(T, axis=1, prepend=T[:, :1])
    x[:, :k, 52] = gaps
    return x, np.full(n, k), (TY - T[:, -1]).astype(np.float32), X.mean(1)


def windows(eyes, ids):
    parts = []
    for k in D.KS:
        for h in D.HS:
            X, T, Y, TY, P = D.training_windows(eyes, ids, k, h)
            if len(X):
                x, L, dt, m = encode(X, T, TY)
                parts.append((x, L, dt, m, Y - m, P))
    return [np.concatenate(z) for z in zip(*parts)]


def to_t(*arrs):
    return [torch.tensor(a).to(DEV) for a in arrs]


def train_fold(eyes, train_ids, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    pats = np.array(sorted({eyes[e]["pat"] for e in train_ids}))
    rng = np.random.default_rng(seed)
    val_p = set(rng.choice(pats, size=int(round(0.1 * len(pats))), replace=False).tolist())
    tr = [e for e in train_ids if eyes[e]["pat"] not in val_p]
    va = [e for e in train_ids if eyes[e]["pat"] in val_p]
    xtr, Ltr, dttr, _, rtr, _ = windows(eyes, tr)
    xva, Lva, dtva, _, rva, _ = windows(eyes, va)
    xtr, Ltr, dttr, rtr = to_t(xtr, Ltr, dttr, rtr.astype(np.float32))
    xva, Lva, dtva, rva = to_t(xva, Lva, dtva, rva.astype(np.float32))
    model = GRUForecaster().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.L1Loss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(50):
        model.train()
        perm = torch.randperm(len(xtr), device=DEV)
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            loss_fn(model(xtr[b], Ltr[b], dttr[b]), rtr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = np.mean([loss_fn(model(xva[s:s + 4096], Lva[s:s + 4096], dtva[s:s + 4096]), rva[s:s + 4096]).item()
                         for s in range(0, len(xva), 4096)])
        if v < best - 1e-4:
            best, best_state, bad = v, {k_: t.detach().clone() for k_, t in model.state_dict().items()}, 0
        else:
            bad += 1
        if bad >= 5:
            break
    model.load_state_dict(best_state)
    print(f"  trained {ep + 1} epochs, best val L1 {best:.3f} dB (train windows {len(xtr)}, val {len(xva)})", flush=True)
    return model


def main():
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    preds = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    for f in range(D.N_FOLDS):
        print(f"fold {f}", flush=True)
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        model = train_fold(eyes, train_ids, D.SEED + f)
        model.eval()
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            hist, ht, tt = z["hist"][ix], z["ht"][ix], z["tt"][ix]
            for h in D.HS:
                ok = ~np.isnan(tt[:, h - 1])
                if not ok.any():
                    continue
                x, L, dt, m = encode(hist[ok], ht[ok], tt[ok, h - 1])
                with torch.no_grad():
                    r = model(*to_t(x, L, dt)).cpu().numpy()
                out = preds[k][ix]
                out[ok, h - 1] = np.clip(m + r, 0, 40)
                preds[k][ix] = out
    for k in D.KS:
        np.save(PRED / f"k{k}__GRU.npy", preds[k])
        y = samples[k][0]["tgt"][:, 0]
        print(f"k={k} GRU MAE(h=1)={np.nanmean(np.abs(preds[k][:, 0] - y)):.3f}")


if __name__ == "__main__":
    main()
