"""
実査読リバッタル用の予備解析 (v)（analysis_plan_v2.md の逸脱の記録、2026-11-20）：
Chronos-2 を単変量（52 測定点を独立の 1 系列 (1, n) に展開）で全層追加学習し、評価用群を予測する。
多変量版（v2_finetune.py）と最適化条件（学習率 1e-5、1,000 ステップ、batch_size=256 系列、min_past=3、prediction_length=3、
シード 20261002 + 分割番号）をそろえ、測定点間アテンションのみを遮断して多変量 vs 単変量の寄与を分離する。

出力（既存 preds/ と分離）：
  plan1/data/processed/v2/preds_posthoc/k{k}__chronos2-uni-ft.npy と __q.npy
  plan1/results/v2/rebuttal_chronos2_uni_ft_runlog.csv
実行（作業ディレクトリは research_protocol_ML）：
  HF_HUB_OFFLINE=1 PYTHONPATH=plan1/src "$USERPROFILE/.venvs/research_ML_plan1-gpu/Scripts/python.exe" plan1/src/v2_finetune_uni.py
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

NAME = "chronos2-uni-ft"
OUT = D.OUT / "preds_posthoc"
RUNLOG = Path("plan1/results/v2/rebuttal_chronos2_uni_ft_runlog.csv")


def sanity_check_univariate_dataset(base, train_sample):
    """単変量展開データで group_ids がすべて独立（クロスアテンション遮断）であることを確認する"""
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
    ds = Chronos2Dataset(
        inputs=train_sample,
        context_length=base.model_context_length,
        prediction_length=Z.H,
        batch_size=256,
        output_patch_size=base.model_output_patch_size,
        min_past=3,
        mode=DatasetMode.TRAIN,
    )
    b = next(iter(ds))
    assert b["context"].shape[0] == 256, f"unexpected batch context rows: {b['context'].shape}"
    n_groups = len(set(b["group_ids"].tolist()))
    assert n_groups == 256, f"expected 256 independent groups, got {n_groups}"
    print(f"[sanity 1] batch context={tuple(b['context'].shape)}, unique group_ids={n_groups}", flush=True)


def sanity_check_zero_shot_match(base, z3):
    """学習 0 ステップの単変量推論が既存のゼロショット k3__chronos2-uni.npy と一致することを確認する"""
    n_chk = 100
    ref = np.load(D.OUT / "preds" / "k3__chronos2-uni.npy")[:n_chk]
    pred_fn = Z.chronos2(False, pipe=base)
    q = np.sort(pred_fn(z3["hist"][:n_chk].transpose(0, 2, 1)), axis=-1).transpose(0, 2, 1, 3)
    p = np.clip(q[..., 4], 0, 40).astype(np.float32)
    p[np.isnan(z3["tt"][:n_chk])] = np.nan
    diff = float(np.nanmax(np.abs(p - ref)))
    assert diff <= 1e-3, f"0-step mismatch vs k3__chronos2-uni.npy: max diff={diff}"
    print(f"[sanity 2] 0-step vs k3__chronos2-uni.npy (n={n_chk}): max diff={diff:.6f} dB", flush=True)


def main():
    from chronos import Chronos2Pipeline
    OUT.mkdir(parents=True, exist_ok=True)
    RUNLOG.parent.mkdir(parents=True, exist_ok=True)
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
        odir = Path(tempfile.gettempdir()) / "plan1_chronos2_uni_ft" / f"fold{f}"
        if odir.exists():
            shutil.rmtree(odir, ignore_errors=True)
        base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=Z.DEV, torch_dtype=torch.float32)
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        train = [eyes[e]["sens"][:, j][None, :].astype(np.float32) for e in train_ids for j in range(52)]
        n_eligible_eyes = sum(1 for e in train_ids if len(eyes[e]["times"]) >= 6)

        if f == 0:
            sanity_check_univariate_dataset(base, train[:1000])
            sanity_check_zero_shot_match(base, samples[3][0])

        t_fit0 = time.time()
        ft = base.fit(
            train,
            prediction_length=Z.H,
            min_past=3,
            learning_rate=1e-5,
            num_steps=1000,
            batch_size=256,
            output_dir=odir,
            seed=seed,
            remove_printer_callback=True,
        )
        min_train = (time.time() - t_fit0) / 60.0

        t_pred0 = time.time()
        predict = Z.chronos2(False, pipe=ft)
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            q = np.sort(predict(z["hist"][ix].transpose(0, 2, 1)), axis=-1).transpose(0, 2, 1, 3)  # (n, H, 52, 9)
            assert not np.isnan(q).any(), f"NaN in quantile prediction at fold={f}, k={k}"
            quant[k][ix] = np.clip(q, 0, 40).astype(np.float32)
            p = np.clip(q[..., 4], 0, 40).astype(np.float32)
            p[np.isnan(z["tt"][ix])] = np.nan
            point[k][ix] = p
        min_pred = (time.time() - t_pred0) / 60.0

        del ft, base
        torch.cuda.empty_cache()
        shutil.rmtree(odir, ignore_errors=True)
        total_min = (time.time() - t0) / 60.0
        log.append(dict(
            fold=f,
            train_eyes=len(train_ids),
            eligible_eyes=n_eligible_eyes,
            train_series=len(train),
            min_train=round(min_train, 2),
            min_pred=round(min_pred, 2),
            min_total=round(total_min, 2),
        ))
        print(f"fold {f} done: train={min_train:.2f}m pred={min_pred:.2f}m total={total_min:.2f}m", flush=True)

    for k in D.KS:
        z = samples[k][0]
        valid = ~np.isnan(z["tt"])
        assert not np.isnan(point[k][valid[:, 0], 0]).any(), f"NaN in valid h=1 at k={k}"
        for h_idx in range(Z.H):
            assert not np.isnan(point[k][valid[:, h_idx], h_idx]).any(), f"NaN in valid h={h_idx+1} at k={k}"
            assert np.isnan(point[k][~valid[:, h_idx], h_idx]).all(), f"non-NaN in invalid h={h_idx+1} at k={k}"
        np.save(OUT / f"k{k}__{NAME}.npy", point[k])
        np.save(OUT / f"k{k}__{NAME}__q.npy", quant[k])
        mae1 = np.nanmean(np.abs(point[k][:, 0] - z["tgt"][:, 0]))
        print(f"k={k} {NAME} MAE(h=1)={mae1:.3f}", flush=True)

    pd.DataFrame(log).to_csv(RUNLOG, index=False)
    print(f"saved runlog to {RUNLOG}", flush=True)


if __name__ == "__main__":
    main()
