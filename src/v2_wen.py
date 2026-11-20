"""
事後解析 (k)（analysis_plan_v2.md の逸脱の記録、2026-11-14 12:59）：Wen らの CascadeNet-5 の再実装。
元のコード：github.com/uw-biomedical-ml/hvfProgression（models.py の get_cascadenet、losses.py の mae。GPL-3.0、Keras 2.2）。
入力は直近の入力検査 1 回を 8×9 の格子に置いたものと、目標までの時間（年）・年齢（年）のチャネル。出力は目標の感度。
学習の組は、学習用群の各眼の 3 回目以降の検査 i と、その 1〜3 回後の検査。打ち切りは本研究の GRU と同じ。
出力：preds_posthoc/k{k}__wen-cascadenet5.npy

実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1-gpu/Scripts/python.exe plan1/src/v2_wen.py
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

import v2_data as D

OUT = D.OUT / "preds_posthoc"
NAME = "wen-cascadenet5"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# 24-2 の 54 点（右眼の向き）を 8×9 の格子に置く：各行の点の数と最初の列
ROWS = [(4, 3), (6, 2), (8, 1), (9, 0), (9, 0), (8, 1), (6, 2), (4, 3)]
BLIND = (26, 35)  # Sens_ の番号（1 始まり）


def grid_index():
    """Sens_1〜54 → (行, 列)。返り値は 52 点（盲点を除く、D.LOCS の順）の (行, 列) と、格子の 52 点のマスク"""
    pos = [(r, c0 + j) for r, (n, c0) in enumerate(ROWS) for j in range(n)]
    assert len(pos) == 54
    keep = [pos[i - 1] for i in range(1, 55) if i not in BLIND]
    rr, cc = np.array([p[0] for p in keep]), np.array([p[1] for p in keep])
    mask = np.zeros((8, 9), np.float32); mask[rr, cc] = 1
    return rr, cc, mask


RR, CC, MASK = grid_index()


def to_grid(sens, dt, age):
    """sens (n, 52), dt (n,), age (n,) → (n, 3, 8, 9)。チャネル：感度、目標までの時間、年齢（公開コードと同じく値をそのまま）"""
    n = len(sens)
    x = np.zeros((n, 3, 8, 9), np.float32)
    x[:, 0, RR, CC] = sens
    x[:, 1] = dt[:, None, None]
    x[:, 2] = age[:, None, None]
    return x


class Block(nn.Module):
    """cascade_block：BN → ReLU → 畳み込み（he_normal）。Keras の BN の既定（momentum 0.99、epsilon 1e-3）に合わせる"""
    def __init__(self, cin, filters, size):
        super().__init__()
        self.bn = nn.BatchNorm2d(cin, eps=1e-3, momentum=0.01)
        self.conv = nn.Conv2d(cin, filters, size, padding="same")
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu"); nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.conv(torch.relu(self.bn(x)))


class CascadeNet(nn.Module):
    def __init__(self, cin=3, num_cn=5):
        super().__init__()
        blocks, c = [], cin
        for filters in (64, 128, 256):
            for _ in range(num_cn):
                blocks.append(Block(c, filters, 3)); c += filters
        self.blocks = nn.ModuleList(blocks)
        self.last = Block(c, 1, 1)

    def forward(self, x):
        feats = [x]
        for b in self.blocks:
            feats.append(b(torch.cat(feats, 1)))
        return self.last(torch.cat(feats, 1))[:, 0]


def masked_mae(pred, y):
    """losses.mae と同じ：各サンプルで 52 点の平均絶対誤差、その平均"""
    m = torch.as_tensor(MASK, device=pred.device)
    return ((pred - y).abs() * m).sum((1, 2)).div(m.sum()).mean()


def pairs(eyes, ids):
    """3 回目以降の検査 i（0 始まりで i ≥ 2）と、その 1〜3 回後の検査の組"""
    X, Y, DT, AGE, P = [], [], [], [], []
    for eid in ids:
        e = eyes[eid]
        n = len(e["times"])
        for i in range(2, n):
            for h in D.HS:
                if i + h < n:
                    X.append(e["sens"][i]); Y.append(e["sens"][i + h])
                    DT.append(e["times"][i + h] - e["times"][i]); AGE.append(e["age"] + e["times"][i]); P.append(e["pat"])
    X, Y = np.stack(X), np.stack(Y)
    y = np.zeros((len(Y), 8, 9), np.float32); y[:, RR, CC] = Y
    return to_grid(X, np.array(DT), np.array(AGE)), y


def train_fold(eyes, train_ids, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    pats = np.array(sorted({eyes[e]["pat"] for e in train_ids}))
    rng = np.random.default_rng(seed)
    val_p = set(rng.choice(pats, size=int(round(0.1 * len(pats))), replace=False).tolist())   # GRU と同じ分け方
    xtr, ytr = pairs(eyes, [e for e in train_ids if eyes[e]["pat"] not in val_p])
    xva, yva = pairs(eyes, [e for e in train_ids if eyes[e]["pat"] in val_p])
    xtr, ytr, xva, yva = (torch.tensor(a, device=DEV) for a in (xtr, ytr, xva, yva))
    model = CascadeNet().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, bad = np.inf, None, 0
    for ep in range(50):
        model.train()
        perm = torch.randperm(len(xtr), device=DEV)
        for s in range(0, len(perm), 32):
            b = perm[s:s + 32]
            if len(b) < 2:
                continue
            opt.zero_grad()
            masked_mae(model(xtr[b]), ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = sum(masked_mae(model(xva[s:s + 2048]), yva[s:s + 2048]).item() * len(xva[s:s + 2048])
                    for s in range(0, len(xva), 2048)) / len(xva)
        if v < best - 1e-4:
            best, best_state, bad = v, {k_: t.detach().clone() for k_, t in model.state_dict().items()}, 0
        else:
            bad += 1
        print(f"  epoch {ep + 1} val MAE {v:.3f}", flush=True)
        if bad >= 5:
            break
    model.load_state_dict(best_state)
    print(f"  trained {ep + 1} epochs, best val MAE {best:.3f} dB (train pairs {len(xtr)}, val {len(xva)})", flush=True)
    return model, dict(epochs=ep + 1, best_val=best, train_pairs=len(xtr), val_pairs=len(xva))


def main():
    OUT.mkdir(exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    preds = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    log = []
    for f in range(D.N_FOLDS):
        print(f"fold {f}", flush=True)
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        model, info = train_fold(eyes, train_ids, D.SEED + f)
        log.append(dict(fold=f, **info))
        model.eval()
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            hist, ht, tt, age0 = z["hist"][ix], z["ht"][ix], z["tt"][ix], meta.age.to_numpy()[ix]
            out = preds[k][ix]
            for h in D.HS:
                ok = ~np.isnan(tt[:, h - 1])
                if not ok.any():
                    continue
                x = to_grid(hist[ok, -1], tt[ok, h - 1] - ht[ok, -1], age0[ok] + ht[ok, -1])
                with torch.no_grad():
                    g = torch.cat([model(torch.tensor(x[s:s + 2048], device=DEV)) for s in range(0, len(x), 2048)]).cpu().numpy()
                out[ok, h - 1] = np.clip(g[:, RR, CC], 0, 40)
            preds[k][ix] = out
    for k in D.KS:
        np.save(OUT / f"k{k}__{NAME}.npy", preds[k])
        y = samples[k][0]["tgt"][:, 0]
        print(f"k={k} {NAME} MAE(h=1)={np.nanmean(np.abs(preds[k][:, 0] - y)):.3f}")
    pd.DataFrame(log).to_csv("plan1/results/v2/posthoc_wen_runlog.csv", index=False)


if __name__ == "__main__":
    main()
