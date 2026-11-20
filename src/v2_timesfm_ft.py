"""
事後解析（analysis_plan_v2.md の逸脱の記録、2026-10-02「TimesFM 2.5 の追加学習」）。
TimesFM 2.5（単変量）を分割ごとに全層の追加学習し、評価用群を予測する。学習条件は Chronos-2 の fit() が実際に使った条件にそろえる。
予測はゼロショットの timesfm25-uni と同じコード・設定（v2_tsfm.timesfm25）で、重みだけを差し替える。

--lora：事後の追加解析（2026-10-03 記録）。公式例（timesfm-forecasting/examples/finetuning/finetune_lora.py）の
LoRA 設定（全線形層、r = 4、alpha = 8、dropout 0.05、AdamW 学習率 1e-4・weight decay 0.01、コサイン減衰）で学習する。
データの切り方・ステップ数・損失・推論は全層版と同じ。

--eyes 5：事後の追加解析（2026-11-14 記録）。全層版の 1 ステップの眼の数を 256 から 5 にする。
Chronos-2 の fit(batch_size=256) は系列の数が 256 以上になるまで眼を足すので、1 ステップは 5 眼（260 系列）である。
全層版（256 眼）はこの約 51 倍のデータを使っていた。出力名は timesfm25-uni-ft5。--lora とは併用しない。

--seed-index s（s ≥ 1）：事後の追加解析（2026-11-14 の (e)）。--eyes 5 と併用し、シードを 20261002 + 1000 s + 分割番号にする。
出力名は timesfm25-uni-ft5-s{s}、予測は preds_posthoc/ に置く。

実行：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft.py [--lora | --eyes 5]
確認だけ：plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft.py --check [--lora]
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

PRED = D.OUT / "preds"
PRED_POSTHOC = D.OUT / "preds_posthoc"
NAME = "timesfm25-uni-ft"
NAME_LORA = "timesfm25-uni-ftlora"
LORA = dict(r=4, lora_alpha=8, lora_dropout=0.05, lr=1e-4, weight_decay=0.01)  # 公式例の既定値
QLEVELS = torch.tensor(Z.QUANTILES)
STEPS, EYES_PER_STEP, MICRO, LR, MIN_PAST = 1000, 256, 16, 1e-5, 3


def load_model():
    """ゼロショットと同じ設定でコンパイルした TimesFM 2.5。model.model が学習する nn.Module"""
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=32, max_horizon=128, normalize_inputs=True, per_core_batch_size=1024,
                                         use_continuous_quantile_head=True, fix_quantile_crossing=True))
    return model


def predictor(model):
    """v2_tsfm.timesfm25 と同じ予測（(N, 52, k) → (N, 52, H, 9)）"""
    def predict(series, times=None):
        N, P, k = series.shape
        _, quant = model.forecast(horizon=Z.H, inputs=list(series.reshape(-1, k).astype(np.float32)))
        return quant[:, :Z.H, 1:].reshape(N, P, Z.H, 9)
    return predict


def pad(ctx_list, p=32):
    """推論（timesfm_2p5_base.forecast）と同じ前方のゼロ詰めとマスク"""
    x = np.zeros((len(ctx_list), p), np.float32); m = np.ones((len(ctx_list), p), bool)
    for i, c in enumerate(ctx_list):
        c = c[-p:]
        x[i, p - len(c):] = c; m[i, p - len(c):] = False
    return x, m


def quantiles_train(mod, inputs, masks):
    """推論（compile の _compiled_decode、horizon ≤ 128 で自己回帰なし）と同じ計算を勾配つきで行う。
    返り値：(B, H, 9) の分位点 0.1〜0.9（中央値は点予測ヘッド、他は連続分位点ヘッド、符号反転と平均）。dB の尺度"""
    from timesfm.torch import util
    mu = inputs.mean(-1, keepdim=True); sigma = inputs.std(-1, keepdim=True)
    x = util.revin(inputs, mu, sigma, reverse=False)

    def decode(x):
        B = x.shape[0]
        pi, pm = x.reshape(B, -1, mod.p), masks.reshape(B, -1, mod.p)
        n = m_ = s_ = torch.zeros(B, device=x.device)
        mus, sigmas = [], []
        for i in range(pi.shape[1]):
            (n, m_, s_), _ = util.update_running_stats(n, m_, s_, pi[:, i], pm[:, i])
            mus.append(m_); sigmas.append(s_)
        cmu, csig = torch.stack(mus, 1), torch.stack(sigmas, 1)
        normed = torch.where(pm, 0.0, util.revin(pi, cmu, csig, reverse=False))
        (_, _, out, qs), _ = mod(normed, pm, None)
        pf = util.revin(out, cmu, csig, reverse=True).reshape(B, -1, mod.o, mod.q)[:, -1]
        qsp = util.revin(qs, cmu, csig, reverse=True).reshape(B, -1, mod.os, mod.q)[:, -1]
        return pf, qsp

    flip = lambda t: torch.cat([t[..., :1], torch.flip(t[..., 1:], dims=(-1,))], dim=-1)
    pf, qsp = decode(x)
    fpf, fqsp = decode(-x)
    pf, qsp = (pf - flip(fpf)) / 2, (qsp - flip(fqsp)) / 2
    med = pf[:, :Z.H, 5:6]
    q = qsp[:, :Z.H, 1:10] - qsp[:, :Z.H, 5:6] + med                     # 連続分位点ヘッド
    q = torch.cat([q[..., :4], med, q[..., 5:]], dim=-1)                  # 中央値は点予測ヘッド
    q = util.revin(q, mu[..., None], sigma[..., None], reverse=True)      # (B, H, 9)
    return torch.clamp(q, min=0.0)  # 推論の infer_is_positive と同じ（視野の入力は常に 0 以上）


def pinball(q, y):
    e = y[..., None] - q
    lv = QLEVELS.to(q.device)
    return torch.maximum(lv * e, (lv - 1) * e).mean()


def add_lora(mod):
    """全線形層に LoRA を挿入し、LoRA の重みだけを学習可能にする（公式例の target_modules="all-linear" に相当）"""
    from peft import LoraConfig, inject_adapter_in_model
    names = [n for n, x in mod.named_modules() if isinstance(x, torch.nn.Linear)]
    cfg = LoraConfig(r=LORA["r"], lora_alpha=LORA["lora_alpha"], lora_dropout=LORA["lora_dropout"], bias="none", target_modules=names)
    inject_adapter_in_model(cfg, mod)
    for n, p in mod.named_parameters():
        p.requires_grad = "lora_" in n
    mod.to(mod.device)
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)


def merge_lora(mod):
    from peft.tuners.lora import LoraLayer
    for x in mod.modules():
        if isinstance(x, LoraLayer):
            x.merge()


def finetune(model, series, seed, lora=False, eyes_per_step=EYES_PER_STEP):
    """series: 学習用の眼の (n, 52) のリスト（n ≥ 6）。全層版は Chronos-2 の fit() と同じ条件、LoRA 版は公式例の条件"""
    mod = model.model
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    if lora:
        n_train = add_lora(mod)
        print(f"  LoRA: 学習するパラメータ {n_train:,}", flush=True)
        opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=LORA["lr"], weight_decay=LORA["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    else:
        opt = torch.optim.AdamW(mod.parameters(), lr=LR, weight_decay=0.0, fused=True)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / STEPS))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    micro = 32 if lora else MICRO  # 勾配累積の単位（GPU メモリに合わせる。勾配は 256 眼分で同じ）
    mod.train(); log = []
    for step in range(STEPS):
        eyes = rng.integers(0, len(series), eyes_per_step)
        opt.zero_grad(set_to_none=True); tot = 0.0
        for s in range(0, eyes_per_step, micro):
            ctx, tgt = [], []
            for e in eyes[s:s + micro]:
                v = series[e]
                cut = int(rng.integers(MIN_PAST, len(v) - Z.H + 1))
                ctx += list(v[:cut].T); tgt.append(v[cut:cut + Z.H].T)    # 52 本の単変量系列
            x, m = pad(ctx)
            x, m = torch.tensor(x, device=mod.device), torch.tensor(m, device=mod.device)
            y = torch.tensor(np.concatenate(tgt), device=mod.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = quantiles_train(mod, x, m)
            loss = pinball(q.float(), y) * (len(eyes[s:s + micro]) / eyes_per_step)
            loss.backward(); tot += loss.item()
        assert np.isfinite(tot), f"step {step}: 損失が NaN（計画どおりここで止める）"
        torch.nn.utils.clip_grad_norm_([p for p in mod.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step()
        if step % 100 == 0 or step == STEPS - 1:
            print(f"  step {step} loss {tot:.4f}", flush=True)
        log.append(tot)
    mod.eval()
    # 予測はゼロショットと同じ float32 で行う（全層版の実行時は TF32 のまま予測した。MAE への影響は +0.00003 dB）
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if lora:
        merge_lora(mod)
    return log


def check(lora=False):
    """実装の確認：(1) 学習前の重みでゼロショット予測を再現、(2) 学習用の順伝播が推論と一致。
    lora = True では LoRA を挿入した直後（B = 0）の重みで確認する"""
    model = load_model(); predict = predictor(model)
    if lora:
        print(f"LoRA: 学習するパラメータ {add_lora(model.model):,}"); model.model.eval()
    z = np.load(D.OUT / "samples_k3.npz")
    hist = z["hist"][:200].transpose(0, 2, 1)
    q = np.sort(predict(hist), axis=-1).transpose(0, 2, 1, 3)
    old = np.load(PRED / "k3__timesfm25-uni__q.npy")[:200]
    print(f"(1) ゼロショットとの最大差 {np.abs(np.clip(q, 0, 40) - old).max():.5f} dB")
    flat = list(hist[:20].reshape(-1, 3))
    x, m = pad(flat)
    with torch.no_grad():
        qt = quantiles_train(model.model, torch.tensor(x, device=model.model.device), torch.tensor(m, device=model.model.device)).cpu().numpy()
    _, qi = model.forecast(horizon=Z.H, inputs=flat)
    qi = qi[:, :Z.H, 1:]
    print(f"(2) 学習用の順伝播と推論の最大差（中央値） {np.abs(qt[..., 4] - qi[..., 4]).max():.5f} dB、"
          f"（全分位点、交差の修正前後を含む） {np.abs(np.sort(qt, -1) - qi).max():.5f} dB")


def main(lora=False, eyes_per_step=EYES_PER_STEP, seed_index=0):
    name = NAME_LORA if lora else NAME
    if eyes_per_step != EYES_PER_STEP:
        assert not lora, "--eyes は全層版だけ（計画どおり、LoRA 版の眼の数は変えない）"
        name = f"{NAME}{eyes_per_step}"
    out = PRED
    if seed_index:
        assert eyes_per_step == 5 and not lora, "--seed-index は --eyes 5 だけ（2026-11-14 の (e)）"
        name, out = f"{name}-s{seed_index}", PRED_POSTHOC
        out.mkdir(exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    point = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
    quant = {k: np.zeros(samples[k][0]["tgt"].shape + (9,), np.float32) for k in D.KS}
    runlog = []
    for f in range(D.N_FOLDS):
        t0 = time.time()
        model = load_model()
        train_ids = [e for e, ff in eye_fold.items() if ff != f]
        D.assert_disjoint(eyes, train_ids, folds, f)
        series = [eyes[e]["sens"].astype(np.float32) for e in train_ids if len(eyes[e]["sens"]) >= MIN_PAST + Z.H]
        print(f"fold {f}: 学習用の眼 {len(series)}", flush=True)
        log = finetune(model, series, D.SEED + 1000 * seed_index + f, lora, eyes_per_step)
        predict = predictor(model)
        for k in D.KS:
            z, meta = samples[k]
            ix = (meta.fold == f).to_numpy()
            q = np.sort(predict(z["hist"][ix].transpose(0, 2, 1)), axis=-1).transpose(0, 2, 1, 3)  # (n, H, 52, 9)
            quant[k][ix] = np.clip(q, 0, 40)
            p = np.clip(q[..., 4], 0, 40)
            p[np.isnan(z["tt"][ix])] = np.nan
            point[k][ix] = p
        runlog.append(dict(fold=f, train_eyes=len(series), loss_first=log[0], loss_last=log[-1],
                           loss_last100=float(np.mean(log[-100:])), minutes=round((time.time() - t0) / 60, 1)))
        print(f"fold {f} done ({runlog[-1]['minutes']} min)", flush=True)
        del model; torch.cuda.empty_cache()
    for k in D.KS:
        np.save(out / f"k{k}__{name}.npy", point[k]); np.save(out / f"k{k}__{name}__q.npy", quant[k])
        y = samples[k][0]["tgt"][:, 0]
        print(f"k={k} {name} MAE(h=1)={np.nanmean(np.abs(point[k][:, 0] - y)):.3f}")
    pd.DataFrame(runlog).to_csv(f"plan1/results/v2/posthoc_{name.replace('timesfm25-uni-', 'timesfm_')}_runlog.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--eyes", type=int, default=EYES_PER_STEP, help="1 ステップの眼の数（全層版のみ。既定 256）")
    ap.add_argument("--seed-index", type=int, default=0)
    a = ap.parse_args()
    check(a.lora) if a.check else main(a.lora, a.eyes, a.seed_index)
