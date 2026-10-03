"""
解析計画 v2 の 3.4：ゼロショット基盤モデル（1〜3 回先、k = 3〜10）と、Chronos-2 の時間共変量版。
各モデルは (N, 52, k) を受け取り、点予測 (N, 3, 52) と分位点 (N, 3, 52, 9) を返す。

例：python plan1/src/v2_tsfm.py --model timesfm25-uni
（Moirai は .venv_moirai、その他は .venv_gpu で実行）
"""
import sys
sys.modules['torchvision'] = None  # 視野予測に不要な torchvision の読み込みを避ける

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

OUT = Path("plan1/data/processed/v2")
PRED = OUT / "preds"
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
H = 3
KS = list(range(3, 11))
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def chronos_bolt(repo):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(repo, device_map=DEV, torch_dtype=torch.float32)

    def predict(series, times=None, bs=8192):
        N, P, k = series.shape
        flat = torch.tensor(series.reshape(-1, k), dtype=torch.float32)
        qs = [pipe.predict_quantiles(flat[s:s + bs], prediction_length=H, quantile_levels=QUANTILES)[0].cpu().numpy()
              for s in range(0, len(flat), bs)]
        return np.concatenate(qs).reshape(N, P, H, 9)
    return predict


def chronos2(multivariate, covariate=False, pipe=None):
    if pipe is None:
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEV, torch_dtype=torch.float32)

    def predict(series, times=None):
        N, P, k = series.shape
        if covariate:
            hist_t, fut_t = times
            inputs = [{"target": series[i].astype(np.float32),
                       "past_covariates": {"time": hist_t[i].astype(np.float32)},
                       "future_covariates": {"time": fut_t[i].astype(np.float32)}} for i in range(N)]
        else:
            inputs = series.astype(np.float32) if multivariate else series.reshape(N * P, 1, k).astype(np.float32)
        q_list, _ = pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=QUANTILES, batch_size=1024)
        return np.stack([t.cpu().numpy() for t in q_list]).reshape(N, P, H, 9)
    return predict


def timesfm25():
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=32, max_horizon=128, normalize_inputs=True, per_core_batch_size=1024,
                                         use_continuous_quantile_head=True, fix_quantile_crossing=True))

    def predict(series, times=None):
        N, P, k = series.shape
        _, quant = model.forecast(horizon=H, inputs=list(series.reshape(-1, k).astype(np.float32)))
        return quant[:, :H, 1:].reshape(N, P, H, 9)  # 最後の軸は [平均, q0.1..q0.9]
    return predict


def timesfm3(multivariate):
    from timesfm3 import TimesFM3Forecaster
    model = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEV, per_core_batch_size=256,
                                               use_variate_attention=multivariate)

    def predict(series, times=None):
        N, P, k = series.shape
        ctx = list(series.astype(np.float32)) if multivariate else list(series.reshape(-1, k).astype(np.float32))
        outs = list(model.predict_batch(contexts=ctx, horizon=H, return_quantiles=True))
        if multivariate:
            q = np.stack([np.asarray(o.quantiles)[:, :H, :] for o in outs])          # (N, 52, H, 9)
        else:
            q = np.stack([np.asarray(o.quantiles).reshape(-1, 9)[:H] for o in outs])  # (N*52, H, 9)
        return q.reshape(N, P, H, 9)
    return predict


def moirai2():
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    assert list(np.round(module.quantile_levels, 2)) == QUANTILES

    def predict(series, times=None, bs=4096):
        N, P, k = series.shape
        model = Moirai2Forecast(module=module, prediction_length=H, context_length=k, target_dim=1,
                                feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        flat = series.reshape(-1, k).astype(np.float32)
        qs = [model.predict(list(flat[s:s + bs])) for s in range(0, len(flat), bs)]  # (b, 9, H)
        return np.concatenate(qs).transpose(0, 2, 1).reshape(N, P, H, 9)
    return predict


MODELS = {
    "chronos-bolt-tiny": lambda: chronos_bolt("amazon/chronos-bolt-tiny"),
    "chronos-bolt-base": lambda: chronos_bolt("amazon/chronos-bolt-base"),
    "chronos2-uni": lambda: chronos2(False),
    "chronos2-multi": lambda: chronos2(True),
    "chronos2-multi-time": lambda: chronos2(True, covariate=True),
    "timesfm25-uni": timesfm25,
    "timesfm3-uni": lambda: timesfm3(False),
    "timesfm3-multi": lambda: timesfm3(True),
    "moirai2-small-uni": moirai2,
}


def future_times(ht, tt):
    """目標の時刻。目標がない h は、最後の入力の時刻 + 入力間隔の中央値 × h で補う（評価には使わない）"""
    med = np.median(np.diff(ht, axis=1), axis=1)
    fill = ht[:, -1:] + med[:, None] * np.arange(1, H + 1)[None]
    return np.where(np.isnan(tt), fill, tt)


def run(name, predict, ks=KS, limit=None, tag=None):
    PRED.mkdir(parents=True, exist_ok=True)
    log = []
    for k in ks:
        z = np.load(OUT / f"samples_k{k}.npz")
        hist, ht, tt, tgt = z["hist"], z["ht"], z["tt"], z["tgt"]
        if limit:
            hist, ht, tt, tgt = hist[:limit], ht[:limit], tt[:limit], tgt[:limit]
        series = hist.transpose(0, 2, 1)
        times = (ht - ht[:, :1], future_times(ht, tt) - ht[:, :1])
        t0 = time.time()
        q = predict(series, times)                       # (N, 52, H, 9)
        q = np.sort(q, axis=-1).transpose(0, 2, 1, 3)    # (N, H, 52, 9)
        assert not np.isnan(q).any(), "予測に欠損"
        point = q[..., 4].copy()
        n_clip = int(((point < 0) | (point > 40))[~np.isnan(tt)].sum())
        point = np.clip(point, 0, 40).astype(np.float32)
        point[np.isnan(tt)] = np.nan
        mae1 = np.nanmean(np.abs(point[:, 0] - tgt[:, 0]))
        print(f"{tag or name} k={k}: N={len(point)} MAE(h=1)={mae1:.3f} clipped={n_clip} ({time.time()-t0:.0f}s)", flush=True)
        if not limit:
            np.save(PRED / f"k{k}__{tag or name}.npy", point)
            np.save(PRED / f"k{k}__{tag or name}__q.npy", np.clip(q, 0, 40).astype(np.float32))
        log.append(dict(model=tag or name, k=k, N=len(point), MAE_h1=mae1, n_clipped=n_clip, seconds=round(time.time() - t0, 1)))
    if not limit:
        p = Path("plan1/results/v2/tsfm_run_log.csv"); p.parent.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(p) if p.exists() else pd.DataFrame()
        if len(old):
            old = old[~((old.model == (tag or name)) & old.k.isin(ks))]
        pd.concat([old, pd.DataFrame(log)]).to_csv(p, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--k", type=int, nargs="+", default=KS)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.model, MODELS[a.model](), a.k, a.limit)
