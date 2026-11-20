"""
解析計画 v2 のデータ準備（analysis_plan_v2.md の 2 章）

- 眼ごとの全経過、患者単位の 5 分割、評価用サンプル（最初の k 回 → k+1〜k+3 回目）、学習用の窓を作る。
- 実行すると plan1/data/processed/v2/ に評価用サンプルを保存する。
"""
from pathlib import Path
import numpy as np
import pandas as pd

CSV = Path("plan1/data/uwhvf_repo/CSV/VF_Data.csv")
OUT = Path("plan1/data/processed/v2")
SEED = 20261002
KS = list(range(3, 11))
HS = (1, 2, 3)
N_FOLDS = 5
LOCS = [f"Sens_{i}" for i in range(1, 55) if i not in (26, 35)]


def load_eyes():
    """眼ごとの全経過を返す：{EyeID: dict(pat, times, sens(n,52), age, sex, mtd)}"""
    df = pd.read_csv(CSV)
    df["EyeID"] = df["PatID"].astype(str) + "_" + df["Eye"].astype(str)
    df = df.sort_values(["EyeID", "FieldN"])
    eyes = {}
    for eid, g in df.groupby("EyeID", sort=False):
        eyes[eid] = dict(pat=int(g["PatID"].iloc[0]), times=g["Time_from_Baseline"].to_numpy(np.float64),
                         sens=g[LOCS].to_numpy(np.float32), age=float(g["Age"].iloc[0]),
                         sex=str(g["Gender"].iloc[0]) if pd.notna(g["Gender"].iloc[0]) else "unknown",
                         mtd=g["MTD"].to_numpy(np.float32))
    return eyes


def assign_folds(eyes):
    """患者を乱数で 5 群に分ける。{PatID: fold}"""
    pats = np.array(sorted({e["pat"] for e in eyes.values()}))
    rng = np.random.default_rng(SEED)
    folds = np.empty(len(pats), dtype=int)
    folds[rng.permutation(len(pats))] = np.arange(len(pats)) % N_FOLDS
    return dict(zip(pats.tolist(), folds.tolist()))


def assert_disjoint(eyes, train_ids, folds, f):
    """学習用の眼に評価用群（fold f）の患者が含まれないことを検査する"""
    train_pats = {eyes[e]["pat"] for e in train_ids}
    eval_pats = {p for p, ff in folds.items() if ff == f}
    assert not (train_pats & eval_pats), f"fold {f}: 学習用と評価用で患者が重複している"
    assert train_pats | eval_pats == set(folds), f"fold {f}: 学習用 + 評価用が全患者に一致しない"


def severity(mtd0):
    return "early" if mtd0 >= -6 else ("moderate" if mtd0 >= -12 else "advanced")


def eval_samples(eyes, folds, k):
    """最初の k 回を入力、k+1〜k+3 回目を目標とする評価用サンプル（k+1 回以上の検査がある眼）"""
    rows = [(eid, e) for eid, e in eyes.items() if len(e["times"]) >= k + 1]
    n = len(rows)
    hist = np.zeros((n, k, 52), np.float32)
    ht = np.zeros((n, k), np.float64)
    tgt = np.full((n, 3, 52), np.nan, np.float32)
    tt = np.full((n, 3), np.nan, np.float64)
    meta = []
    for i, (eid, e) in enumerate(rows):
        hist[i], ht[i] = e["sens"][:k], e["times"][:k]
        for h in HS:
            if len(e["times"]) >= k + h:
                tgt[i, h - 1], tt[i, h - 1] = e["sens"][k + h - 1], e["times"][k + h - 1]
        gaps = np.diff(e["times"][: min(len(e["times"]), k + 1)])
        meta.append(dict(EyeID=eid, PatID=e["pat"], fold=folds[e["pat"]], age=e["age"], sex=e["sex"],
                         base_mtd=float(e["mtd"][0]), severity=severity(e["mtd"][0]),
                         regular=bool(len(gaps) == k and np.all((gaps >= 0.75) & (gaps <= 1.5)))))
    return hist, ht, tgt, tt, pd.DataFrame(meta)


def training_windows(eyes, eye_ids, k, h, first_only=False):
    """学習用の窓：指定した眼の、連続する k 回（開始位置は任意）とその h 回後の目標。
    first_only=True では開始位置 0（第 1 回から始まる窓）だけにする（事後解析 (f)、2026-11-14）"""
    X, T, Y, TY, P = [], [], [], [], []
    for eid in eye_ids:
        e = eyes[eid]
        n = len(e["times"])
        for s in range(0, min(n - k - h + 1, 1) if first_only else n - k - h + 1):
            X.append(e["sens"][s:s + k]); T.append(e["times"][s:s + k])
            Y.append(e["sens"][s + k + h - 1]); TY.append(e["times"][s + k + h - 1]); P.append(e["pat"])
    if not X:
        return (np.zeros((0, k, 52), np.float32), np.zeros((0, k)), np.zeros((0, 52), np.float32), np.zeros(0), np.zeros(0, int))
    return np.stack(X), np.stack(T), np.stack(Y), np.array(TY), np.array(P)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eyes = load_eyes()
    folds = assign_folds(eyes)
    rows = []
    for k in KS:
        hist, ht, tgt, tt, meta = eval_samples(eyes, folds, k)
        np.savez_compressed(OUT / f"samples_k{k}.npz", hist=hist, ht=ht, tgt=tgt, tt=tt)
        meta.to_csv(OUT / f"meta_k{k}.csv", index=False)
        for h in HS:
            ok = ~np.isnan(tt[:, h - 1])
            rows.append(dict(k=k, h=h, eyes=int(ok.sum()), patients=meta.PatID[ok].nunique(),
                             reported=bool(ok.sum() >= 100)))
    pd.DataFrame(rows).to_csv(OUT / "cells.csv", index=False)
    print(pd.DataFrame(rows).pivot(index="k", columns="h", values="eyes"))
    print("fold sizes (patients):", pd.Series(folds).value_counts().sort_index().tolist())


if __name__ == "__main__":
    main()
