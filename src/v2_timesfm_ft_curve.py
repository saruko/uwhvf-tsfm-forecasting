"""
事後解析 (j)（analysis_plan_v2.md の逸脱の記録、2026-11-14 12:59）：TimesFM 2.5 の全層の追加学習の経過。
v2_timesfm_ft.py の全層版（256 眼/step と 5 眼/step）を同じ設定・同じシードで学習し直し、
ステップ 20、50、100、200、500、1000 で評価用群を予測する。途中の時点は選択に使わない。
予測：preds_posthoc/k{k}__timesfm25-uni-ft{E}-c{step}.npy（点予測）と __q.npy（分位点）。E は 256 または 5。
ステップ 1000 の予測が既存の timesfm25-uni-ft / timesfm25-uni-ft5 を再現するかを確かめる。

実行（作業ディレクトリは research_protocol_ML）：
  ~/.venvs/research_ML_plan1-gpu/Scripts/python.exe plan1/src/v2_timesfm_ft_curve.py --eyes 5
  ~/.venvs/research_ML_plan1-gpu/Scripts/python.exe plan1/src/v2_timesfm_ft_curve.py --eyes 256
"""
import sys
sys.modules['torchvision'] = None

import argparse
import time
import numpy as np
import pandas as pd
import torch

import v2_data as D
import v2_tsfm as Z
import v2_timesfm_ft as F

CHECKPOINTS = (20, 50, 100, 200, 500, 1000)
OUT = D.OUT / "preds_posthoc"


def predict_fold(model, samples, f, store, step):
    """v2_timesfm_ft.main と同じ予測。float32 で行い、終わったら学習の状態に戻す"""
    mod = model.model
    mod.eval()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    predict = F.predictor(model)
    with torch.no_grad():
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            q = np.sort(predict(z["hist"][ix].transpose(0, 2, 1)), axis=-1).transpose(0, 2, 1, 3)
            p = np.clip(q[..., 4], 0, 40)
            p[np.isnan(z["tt"][ix])] = np.nan
            store[step]["point"][k][ix] = p
            store[step]["quant"][k][ix] = np.clip(q, 0, 40)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    mod.train()


def finetune_curve(model, series, seed, eyes_per_step, on_checkpoint):
    """v2_timesfm_ft.finetune の全層版と同じ学習。CHECKPOINTS のステップの後で on_checkpoint(step) を呼ぶ"""
    mod = model.model
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(mod.parameters(), lr=F.LR, weight_decay=0.0, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / F.STEPS))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    micro = F.MICRO
    mod.train(); log = []
    for step in range(F.STEPS):
        eyes = rng.integers(0, len(series), eyes_per_step)
        opt.zero_grad(set_to_none=True); tot = 0.0
        for s in range(0, eyes_per_step, micro):
            ctx, tgt = [], []
            for e in eyes[s:s + micro]:
                v = series[e]
                cut = int(rng.integers(F.MIN_PAST, len(v) - Z.H + 1))
                ctx += list(v[:cut].T); tgt.append(v[cut:cut + Z.H].T)
            x, m = F.pad(ctx)
            x, m = torch.tensor(x, device=mod.device), torch.tensor(m, device=mod.device)
            y = torch.tensor(np.concatenate(tgt), device=mod.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = F.quantiles_train(mod, x, m)
            loss = F.pinball(q.float(), y) * (len(eyes[s:s + micro]) / eyes_per_step)
            loss.backward(); tot += loss.item()
        assert np.isfinite(tot), f"step {step}: 損失が NaN"
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step(); sched.step()
        log.append(tot)
        if step + 1 in CHECKPOINTS:
            on_checkpoint(step + 1)
            print(f"  step {step + 1} loss(last 20) {np.mean(log[-20:]):.4f}", flush=True)
    return log


def main(eyes_per_step):
    name = f"timesfm25-uni-ft{eyes_per_step}"
    old_name = "timesfm25-uni-ft" if eyes_per_step == 256 else "timesfm25-uni-ft5"
    OUT.mkdir(exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    store = {c: dict(point={k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS},
                     quant={k: np.zeros(samples[k][0]["tgt"].shape + (9,), np.float32) for k in D.KS}) for c in CHECKPOINTS}
    runlog = []
    for f in range(D.N_FOLDS):
        t0 = time.time()
        model = F.load_model()
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        series = [eyes[e]["sens"].astype(np.float32) for e in train_ids if len(eyes[e]["sens"]) >= F.MIN_PAST + Z.H]
        print(f"fold {f}: 学習用の眼 {len(series)}", flush=True)
        log = finetune_curve(model, series, D.SEED + f, eyes_per_step, lambda c: predict_fold(model, samples, f, store, c))
        runlog.append(dict(eyes_per_step=eyes_per_step, fold=f, train_eyes=len(series),
                           **{f"loss_mean_to_{c}": float(np.mean(log[max(0, c - 20):c])) for c in CHECKPOINTS},
                           minutes=round((time.time() - t0) / 60, 1)))
        print(f"fold {f} done ({runlog[-1]['minutes']} min)", flush=True)
        del model; torch.cuda.empty_cache()
    for c in CHECKPOINTS:
        for k in D.KS:
            np.save(OUT / f"k{k}__{name}-c{c}.npy", store[c]["point"][k])
            np.save(OUT / f"k{k}__{name}-c{c}__q.npy", store[c]["quant"][k])
    # 再現の確認：ステップ 1000 と既存の予測
    diffs = []
    for k in D.KS:
        old = np.load(F.PRED / f"k{k}__{old_name}.npy"); new = store[1000]["point"][k]
        ok = ~np.isnan(old)
        diffs.append(np.abs(old[ok] - new[ok]))
    d = np.concatenate(diffs)
    print(f"再現：ステップ 1000 と {old_name} の差 最大 {d.max():.4f} dB、平均 {d.mean():.5f} dB")
    pd.DataFrame(runlog).to_csv(f"plan1/results/v2/posthoc_timesfm_curve_runlog_{eyes_per_step}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eyes", type=int, required=True, choices=(5, 256))
    main(ap.parse_args().eyes)
