"""
解析計画 v2 の 3.3（基盤モデルの追加学習）：Chronos-2（多変量、等間隔）を分割ごとに全層の追加学習し、評価用群を予測する。
実行：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_finetune.py
"""
import sys
sys.modules['torchvision'] = None

import numpy as np
import pandas as pd
import torch
from transformers import set_seed

import v2_data as D
import v2_tsfm as Z

PRED = D.OUT / "preds"
NAME = "chronos2-multi-ft"


def main():
    from chronos import Chronos2Pipeline
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    point = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    quant = {k: np.zeros(samples[k][0]["tgt"].shape + (9,), np.float32) for k in D.KS}
    for f in range(D.N_FOLDS):
        set_seed(D.SEED + f)
        base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=Z.DEV, torch_dtype=torch.float32)
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        train = [eyes[e]["sens"].T.astype(np.float32) for e in train_ids]  # (52, n)
        ft = base.fit(train, prediction_length=Z.H, min_past=3, learning_rate=1e-5, num_steps=1000, batch_size=256,
                      output_dir=f"plan1/chronos-2-finetuned/fold{f}", seed=D.SEED + f, remove_printer_callback=True)
        predict = Z.chronos2(True, pipe=ft)
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            q = np.sort(predict(z["hist"][ix].transpose(0, 2, 1)), axis=-1).transpose(0, 2, 1, 3)  # (n, H, 52, 9)
            quant[k][ix] = np.clip(q, 0, 40)
            p = np.clip(q[..., 4], 0, 40)
            p[np.isnan(z["tt"][ix])] = np.nan
            point[k][ix] = p
        print(f"fold {f} done", flush=True)
    for k in D.KS:
        np.save(PRED / f"k{k}__{NAME}.npy", point[k]); np.save(PRED / f"k{k}__{NAME}__q.npy", quant[k])
        y = samples[k][0]["tgt"][:, 0]
        print(f"k={k} {NAME} MAE(h=1)={np.nanmean(np.abs(point[k][:, 0] - y)):.3f}")


if __name__ == "__main__":
    main()
