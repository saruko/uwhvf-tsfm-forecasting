"""
査読対応の事後解析 (d) ローリング・オリジン評価（analysis_plan_v2.md の 2026-10-03 の項）。
各眼の経過の途中（開始位置 start >= 1）の連続する k 回から 1 回先を予測する。k = 3, 5, 8。
患者の分割は主解析と同じ。学習する手法は評価用群を除いた学習用群で学習する。
追加学習した Chronos-2 は保存済みの plan1/chronos-2-finetuned/fold*/finetuned-ckpt を使う（再学習しない）。

実行：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_rolling_eval.py
出力：plan1/data/processed/v2/rolling/{samples_k*.npz, meta_k*.csv, preds/k*__*.npy}
      plan1/results/v2/addl_rolling_vs_reference.csv, addl_rolling_mae.csv
"""
import sys
sys.modules['torchvision'] = None

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

import v2_data as D
import v2_classical as C
import v2_gru as G
import v2_stats as S
import v2_tsfm as Z

ROLL = D.OUT / "rolling"
RPRED = ROLL / "preds"
RES = Path("plan1/results/v2")
RKS = (3, 5, 8)
START_BINS = [(1, 2, "start 1-2"), (3, 5, "start 3-5"), (6, 10 ** 6, "start >=6")]
ZS = {"chronos2-multi": lambda: Z.chronos2(True), "timesfm25-uni": Z.timesfm25}


def rolling_samples(eyes, folds, k, min_start=1):
    """開始位置 start >= min_start の、連続する k 回の入力と 1 回先の目標"""
    hist, ht, tgt, tt, meta = [], [], [], [], []
    for eid, e in eyes.items():
        n = len(e["times"])
        for s in range(min_start, n - k):
            hist.append(e["sens"][s:s + k]); ht.append(e["times"][s:s + k])
            tgt.append(e["sens"][s + k]); tt.append(e["times"][s + k])
            meta.append(dict(EyeID=eid, PatID=e["pat"], fold=folds[e["pat"]], start=s, n_prior=s + k))
    if not hist:
        return np.zeros((0, k, 52), np.float32), np.zeros((0, k)), np.zeros((0, 52), np.float32), np.zeros(0), pd.DataFrame(meta)
    return (np.array(hist, np.float32), np.array(ht, np.float64), np.array(tgt, np.float32), np.array(tt, np.float64),
            pd.DataFrame(meta))


def median_point(q):
    """(N, 52, H, 9) → 1 回先の点予測 (N, 52)"""
    return np.clip(np.sort(q, axis=-1)[:, :, 0, 4], 0, 40).astype(np.float32)


def main():
    from chronos import Chronos2Pipeline
    ROLL.mkdir(parents=True, exist_ok=True); RPRED.mkdir(parents=True, exist_ok=True)
    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    train_ids = {f: [eid for eid, ff in eye_fold.items() if ff != f] for f in range(D.N_FOLDS)}
    smp = {}
    for k in RKS:
        hist, ht, tgt, tt, meta = rolling_samples(eyes, folds, k)
        np.savez_compressed(ROLL / f"samples_k{k}.npz", hist=hist, ht=ht, tgt=tgt, tt=tt); meta.to_csv(ROLL / f"meta_k{k}.csv", index=False)
        smp[k] = (hist, ht, tgt, tt, meta)
        print(f"k={k}: {len(hist)} windows, {meta.EyeID.nunique()} eyes, {meta.PatID.nunique()} patients", flush=True)
    preds = {k: {} for k in RKS}

    # ---- 学習しない手法、MeanDrift、混合モデル、リッジ（分割ごとに学習用群から推定）
    drift = {f: C.fit_drift(eyes, train_ids[f]) for f in range(D.N_FOLDS)}
    mixed = {f: C.fit_mixed(eyes, train_ids[f]) for f in range(D.N_FOLDS)}
    for k in RKS:
        hist, ht, tgt, tt, meta = smp[k]
        tt3 = np.repeat(tt[:, None], 3, axis=1)
        simple = C.simple_methods(hist, ht, tt3)
        for name, p in simple.items():
            preds[k][name] = C.clip(p[:, 0])
        for name in ("MeanDrift", "Mixed", "Ridge"):
            preds[k][name] = np.zeros((len(hist), 52), np.float32)
        for f in range(D.N_FOLDS):
            ix = (meta.fold == f).to_numpy()
            preds[k]["MeanDrift"][ix] = C.clip(hist[ix].mean(1) + drift[f][None] * (tt[ix] - ht[ix].mean(1))[:, None])
            preds[k]["Mixed"][ix] = C.clip(C.predict_mixed(hist[ix], ht[ix], tt3[ix], *mixed[f])[:, 0])
            model, _ = C.fit_ridge(eyes, train_ids[f], k)
            preds[k]["Ridge"][ix] = C.clip(hist[ix].mean(1) + model.predict(C.ridge_features(hist[ix], ht[ix], tt[ix])))
        print(f"classical done k={k}", flush=True)

    # ---- GRU（分割ごとに学習。v2_gru.py と同じ条件）
    for k in RKS:
        preds[k]["GRU"] = np.zeros((len(smp[k][0]), 52), np.float32)
    for f in range(D.N_FOLDS):
        model = G.train_fold(eyes, train_ids[f], D.SEED + f); model.eval()
        for k in RKS:
            hist, ht, tgt, tt, meta = smp[k]
            ix = (meta.fold == f).to_numpy()
            x, L, dt, m = G.encode(hist[ix], ht[ix], tt[ix])
            with torch.no_grad():
                r = model(*G.to_t(x, L, dt)).cpu().numpy()
            preds[k]["GRU"][ix] = np.clip(m + r, 0, 40)
        del model
    print("GRU done", flush=True)

    # ---- ゼロショット基盤モデル
    for name, make in ZS.items():
        predict = make()
        for k in RKS:
            hist, ht, tgt, tt, meta = smp[k]
            preds[k][name] = median_point(predict(hist.transpose(0, 2, 1)))
        print(f"{name} done", flush=True)
        del predict
        torch.cuda.empty_cache()

    # ---- 追加学習した Chronos-2（分割ごとの保存済みチェックポイント）
    for k in RKS:
        preds[k]["chronos2-multi-ft"] = np.zeros((len(smp[k][0]), 52), np.float32)
    for f in range(D.N_FOLDS):
        ck = f"plan1/chronos-2-finetuned/fold{f}/finetuned-ckpt"
        pipe = Chronos2Pipeline.from_pretrained(ck, device_map=Z.DEV, torch_dtype=torch.float32)
        predict = Z.chronos2(True, pipe=pipe)
        for k in RKS:
            hist, ht, tgt, tt, meta = smp[k]
            ix = (meta.fold == f).to_numpy()
            preds[k]["chronos2-multi-ft"][ix] = median_point(predict(hist[ix].transpose(0, 2, 1)))
        del pipe, predict
        torch.cuda.empty_cache()
        print(f"chronos2 ft fold {f} done", flush=True)

    for k in RKS:
        for name, p in preds[k].items():
            np.save(RPRED / f"k{k}__{name}.npy", p)
    stats(smp, preds)


def stats(smp, preds):
    """基準（MeanDrift）・指数平滑化との MAE の差。k 別、k まとめ、開始位置別。患者単位ブートストラップ。"""
    methods = sorted(preds[RKS[0]])
    meta = pd.concat([smp[k][4].assign(k=k) for k in RKS], ignore_index=True)
    err = {m: np.concatenate([np.abs(preds[k][m] - smp[k][2]).mean(1) for k in RKS]) for m in methods}
    rows, mae_rows = [], []
    masks = [("all k", np.ones(len(meta), bool))] + [(f"k={k}", (meta.k == k).to_numpy()) for k in RKS]
    for lab, lo, hi in [(b[2], b[0], b[1]) for b in START_BINS]:
        masks.append((lab + " (all k)", ((meta.start >= lo) & (meta.start <= hi)).to_numpy()))
    for lab, mk in masks:
        if mk.sum() < 100:
            continue
        for m in methods:
            mae_rows.append(dict(stratum=lab, method=m, MAE=err[m][mk].mean(), n=int(mk.sum()), patients=meta.PatID[mk].nunique()))
            if m != S.REF:
                r = S.compare(err, meta, mk, m, S.REF); r.update(stratum=lab, comparator_kind="reference"); rows.append(r)
        r = S.compare(err, meta, mk, "chronos2-multi-ft", "SES_a0.5"); r.update(stratum=lab, comparator_kind="ft_vs_ses"); rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "addl_rolling_vs_reference.csv", index=False)
    pd.DataFrame(mae_rows).to_csv(RES / "addl_rolling_mae.csv", index=False)
    pd.set_option("display.width", 220)
    show = pd.DataFrame(rows)
    print(show[show.stratum == "all k"][["method", "reference", "MAE_method", "MAE_reference", "diff", "lo95", "hi95", "comparator_kind"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
