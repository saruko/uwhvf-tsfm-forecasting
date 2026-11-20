"""
探索的解析 (o)（analysis_plan_v2.md の逸脱の記録、2026-11-14 21:41）：検査時刻を共変量にした Chronos-2 の追加学習。
主解析の追加学習（v2_finetune.py）と同じ設定で、各眼の検査時刻（その眼の最初の検査からの年）を、将来の値も既知の共変量として加える。
予測はゼロショットの時間共変量版（v2_tsfm.py の chronos2-multi-time）と同じ入力。学習済みの重みは一時フォルダに置き、予測後に消す。
出力：data/processed/v2/preds_posthoc/k{k}__chronos2-multi-time-ft.npy と __q.npy、results/v2/posthoc_ft_time_runlog.csv
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1-gpu/Scripts/python.exe plan1/src/v2_finetune_time.py
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path
sys.modules['torchvision'] = None

import numpy as np
import pandas as pd
import torch
from transformers import set_seed

import v2_data as D
import v2_tsfm as Z

NAME = "chronos2-multi-time-ft"
OUT = D.OUT / "preds_posthoc"


def main():
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_list_of_dicts
    OUT.mkdir(exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    point = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    quant = {k: np.zeros(samples[k][0]["tgt"].shape + (9,), np.float32) for k in D.KS}
    log = []
    for f in range(D.N_FOLDS):
        t0 = time.time()
        seed = D.SEED + f
        set_seed(seed)
        odir = Path(tempfile.gettempdir()) / "plan1_chronos2_time" / f"fold{f}"
        base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=Z.DEV, torch_dtype=torch.float32)
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        data = [{"target": eyes[e]["sens"].T.astype(np.float32),
                 "past_covariates": {"time": (eyes[e]["times"] - eyes[e]["times"][0]).astype(np.float32)}} for e in train_ids]
        train = from_list_of_dicts(data, prediction_length=Z.H, known_covariates_names=["time"], use_target_encoding=False)
        ft = base.fit(train, prediction_length=Z.H, min_past=3, learning_rate=1e-5, num_steps=1000, batch_size=256,
                      output_dir=odir, seed=seed, remove_printer_callback=True)
        predict = Z.chronos2(True, covariate=True, pipe=ft)
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            ht, tt = z["ht"][ix], z["tt"][ix]
            times = (ht - ht[:, :1], Z.future_times(ht, tt) - ht[:, :1])
            q = np.sort(predict(z["hist"][ix].transpose(0, 2, 1), times), axis=-1).transpose(0, 2, 1, 3)  # (n, H, 52, 9)
            assert not np.isnan(q).any()
            quant[k][ix] = np.clip(q, 0, 40)
            p = np.clip(q[..., 4], 0, 40)
            p[np.isnan(tt)] = np.nan
            point[k][ix] = p
        del ft
        shutil.rmtree(odir, ignore_errors=True)
        log.append(dict(fold=f, train_eyes=len(train_ids), minutes=round((time.time() - t0) / 60, 1)))
        print(f"fold {f} done ({log[-1]['minutes']} min)", flush=True)
    for k in D.KS:
        np.save(OUT / f"k{k}__{NAME}.npy", point[k])
        np.save(OUT / f"k{k}__{NAME}__q.npy", quant[k])
        y = samples[k][0]["tgt"][:, 0]
        print(f"k={k} {NAME} MAE(h=1)={np.nanmean(np.abs(point[k][:, 0] - y)):.3f}")
    pd.DataFrame(log).to_csv("plan1/results/v2/posthoc_ft_time_runlog.csv", index=False)


if __name__ == "__main__":
    main()
