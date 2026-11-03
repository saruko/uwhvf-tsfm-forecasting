"""
時系列基盤モデルのゼロショット推論（全モデル共通の入口）

各モデルは (N, 52, k) の系列を受け取り、次回1ステップの
点予測 (N, 52) と分位点 [0.1..0.9] (N, 52, 9) を返す。
検査間隔は使わない（等間隔とみなす = 計画書 5.2 の方法A）。

例: python plan1/src/run_tsfm.py --model chronos2-multi --cohorts k3 k4
"""
import sys
# 視野予測に不要なtorchvisionのABI不整合エラーを回避
sys.modules['torchvision'] = None

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COHORTS = ["k3", "k4", "k5", "k3_skip1", "k4_skip1", "k5_skip1"]


def chronos_bolt(repo):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(repo, device_map="cpu", torch_dtype=torch.float32)

    def predict(series, batch_size=4096):
        N, P, k = series.shape
        flat = torch.tensor(series.reshape(-1, k), dtype=torch.float32)
        qs = []
        for s in range(0, len(flat), batch_size):
            q, _ = pipe.predict_quantiles(flat[s:s + batch_size], prediction_length=1,
                                          quantile_levels=QUANTILES)
            qs.append(q[:, 0, :].numpy())
        q = np.concatenate(qs).reshape(N, P, 9)
        return q[..., 4], q
    return predict


def chronos2(multivariate):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", torch_dtype=torch.float32)

    def predict(series):
        N, P, k = series.shape
        # 多変量：1眼の52点を1つの多変量系列として渡す / 単変量：各点を独立に渡す
        inputs = series if multivariate else series.reshape(N * P, 1, k)
        q_list, _ = pipe.predict_quantiles(inputs.astype(np.float32), prediction_length=1,
                                           quantile_levels=QUANTILES, batch_size=1024)
        q = np.stack([t[:, 0, :].numpy() for t in q_list]).reshape(N, P, 9)
        return q[..., 4], q
    return predict


def timesfm25():
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=32, max_horizon=128, normalize_inputs=True,
                                         per_core_batch_size=1024, use_continuous_quantile_head=True,
                                         fix_quantile_crossing=True))

    def predict(series):
        N, P, k = series.shape
        point, quant = model.forecast(horizon=1, inputs=list(series.reshape(-1, k).astype(np.float32)))
        # quant の最後の軸は [平均, q0.1 .. q0.9]
        q = quant[:, 0, 1:].reshape(N, P, 9)
        return q[..., 4], q
    return predict


def timesfm3(multivariate):
    from timesfm3 import TimesFM3Forecaster
    model = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device="cpu",
                                               per_core_batch_size=256,
                                               use_variate_attention=multivariate)

    def predict(series):
        N, P, k = series.shape
        ctx = list(series.astype(np.float32)) if multivariate else list(series.reshape(-1, k).astype(np.float32))
        outs = list(model.predict_batch(contexts=ctx, horizon=1, return_quantiles=True))
        q = np.stack([np.asarray(o.quantiles)[..., 0, :] if multivariate else np.asarray(o.quantiles).reshape(-1)[-9:]
                      for o in outs])
        q = q.reshape(N, P, 9)
        return q[..., 4], q
    return predict


def moirai2():
    # uni2ts は古い numpy・scipy を要求するので、別環境 .venv_moirai で実行する
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")
    assert list(np.round(module.quantile_levels, 2)) == QUANTILES

    def predict(series, batch_size=4096):
        N, P, k = series.shape
        model = Moirai2Forecast(module=module, prediction_length=1, context_length=k, target_dim=1,
                                feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
        flat = series.reshape(-1, k).astype(np.float32)
        qs = [model.predict(list(flat[s:s + batch_size]))[:, :, 0] for s in range(0, len(flat), batch_size)]
        q = np.concatenate(qs).reshape(N, P, 9)
        return q[..., 4], q
    return predict


MODELS = {
    "moirai2-small-uni": moirai2,
    "chronos-bolt-tiny": lambda: chronos_bolt("amazon/chronos-bolt-tiny"),
    "chronos-bolt-base": lambda: chronos_bolt("amazon/chronos-bolt-base"),
    "chronos2-uni": lambda: chronos2(False),
    "chronos2-multi": lambda: chronos2(True),
    "timesfm25-uni": timesfm25,
    "timesfm3-uni": lambda: timesfm3(False),
    "timesfm3-multi": lambda: timesfm3(True),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--cohorts", nargs="+", default=COHORTS)
    parser.add_argument("--limit", type=int, default=None, help="動作確認用に先頭N眼だけ使う")
    args = parser.parse_args()

    processed_dir = Path("plan1/data/processed")
    pred_dir = processed_dir / "preds"
    pred_dir.mkdir(exist_ok=True)
    predict = MODELS[args.model]()

    log = []
    for cohort in args.cohorts:
        data = np.load(processed_dir / f"cohort_{cohort}.npz")
        series = data["HistSens"].transpose(0, 2, 1)   # (N, 52, k)
        target = data["TargetSens"]
        if args.limit:
            series, target = series[:args.limit], target[:args.limit]

        t0 = time.time()
        point, q = predict(series)
        sec = time.time() - t0
        assert point.shape == target.shape and not np.isnan(point).any(), "予測に欠損または形の不一致"

        n_clip = int(((point < 0) | (point > 40)).sum())
        point = np.clip(point, 0.0, 40.0).astype(np.float32)
        mae = np.abs(point - target).mean(axis=1).mean()
        print(f"{args.model} {cohort}: N={len(point)} MAE={mae:.3f} dB clipped={n_clip} ({sec:.0f}s)")

        if not args.limit:
            np.save(pred_dir / f"{cohort}__{args.model}.npy", point)
            np.save(pred_dir / f"{cohort}__{args.model}__q.npy", np.clip(q, 0.0, 40.0).astype(np.float32))
        log.append({"model": args.model, "cohort": cohort, "N": len(point), "MAE": mae,
                    "n_clipped": n_clip, "seconds": round(sec, 1)})

    if not args.limit:
        log_path = processed_dir / "tsfm_run_log.csv"
        old = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
        if len(old):
            old = old[~((old["model"] == args.model) & old["cohort"].isin(args.cohorts))]
        pd.concat([old, pd.DataFrame(log)]).to_csv(log_path, index=False)


if __name__ == "__main__":
    main()
