"""
探索的解析 (u)（analysis_plan_v2.md、2026-11-15 に実行前に記録）：入れ子の交差適合による区間の較正。
評価する分割 f、校正に使う分割 g（≠ f）の組ごとに、f と g を除く 3 分割で学習し直し、g の評価用サンプルを予測する。
分割 f の区間 = 既存の予測（M_f）+ 4 つの g の残差（入れ子のモデル M_{f,g} の残差）の分位点。
対象：基準（MeanDrift）、追加学習した Chronos-2（chronos2-multi-ft）、全層の TimesFM 2.5（5 眼/ステップ、timesfm25-uni-ft5）。
学習の設定は既存のスクリプトと同じ。シード：20261002 + 10000 + 10 f + g。

実行（作業ディレクトリは research_protocol_ML）：
  学習と予測：PYTHONPATH=plan1/src ~/.venvs/research_ML_plan1-gpu/Scripts/python.exe plan1/src/v2_intervals_nested.py --fit [--methods ...]
  区間の計算：PYTHONPATH=plan1/src ~/.venvs/research_ML_plan1-gpu/Scripts/python.exe plan1/src/v2_intervals_nested.py --calibrate
予測：plan1/data/processed/v2/preds_nested/k{k}__{method}__f{f}.npy（f 以外の分割の行に M_{f,g} の予測、f の行は NaN）
出力：plan1/results/v2/posthoc_intervals_nested.csv、_nested_audit.csv、_nested_offsets.csv、_nested_compare.csv、_nested_runlog.csv
"""
import sys
sys.modules['torchvision'] = None

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import RES, REF

NEST = D.OUT / "preds_nested"
TRAINED = ["MeanDrift", "chronos2-multi-ft", "timesfm25-uni-ft5"]
assert REF == "MeanDrift"


def seed_of(f, g):
    return D.SEED + 10000 + 10 * f + g


def train_ids_excluding(eyes, folds, eye_fold, f, g):
    ids = [e for e, ff in eye_fold.items() if ff not in (f, g)]
    pats = {eyes[e]["pat"] for e in ids}
    excl = {p for p, ff in folds.items() if ff in (f, g)}
    assert not (pats & excl), f"(f={f}, g={g})：学習用に除くべき分割の患者が含まれる"
    assert pats | excl == set(folds)
    return ids


def fit_predict(method, eyes, train_ids, seed, hist):
    """train_ids で学習し、hist（(n, k, 52) のリスト、k ごと）の点予測 (n, H, 52) を返す"""
    if method == "MeanDrift":
        import v2_classical as C
        d = C.fit_drift(eyes, train_ids)
        return lambda h, ht, tt: C.clip(h.mean(1)[:, None, :] + d[None, None, :] * (tt - ht.mean(1, keepdims=True))[:, :, None])
    import torch
    import v2_tsfm as Z
    if method == "chronos2-multi-ft":
        from transformers import set_seed
        from chronos import Chronos2Pipeline
        set_seed(seed)
        odir = Path(tempfile.gettempdir()) / "plan1_chronos2_nested" / f"s{seed}"
        base = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=Z.DEV, torch_dtype=torch.float32)
        train = [eyes[e]["sens"].T.astype(np.float32) for e in train_ids]
        ft = base.fit(train, prediction_length=Z.H, min_past=3, learning_rate=1e-5, num_steps=1000, batch_size=256,
                      output_dir=odir, seed=seed, remove_printer_callback=True)
        predict = Z.chronos2(True, pipe=ft)
        cleanup = lambda: shutil.rmtree(odir, ignore_errors=True)
    elif method == "timesfm25-uni-ft5":
        import v2_timesfm_ft as T
        model = T.load_model()
        series = [eyes[e]["sens"].astype(np.float32) for e in train_ids if len(eyes[e]["sens"]) >= T.MIN_PAST + Z.H]
        T.finetune(model, series, seed, False, 5)
        predict = T.predictor(model)
        cleanup = lambda: None
    else:
        raise ValueError(method)

    def run(h, ht, tt):
        q = np.sort(predict(h.transpose(0, 2, 1)), axis=-1).transpose(0, 2, 1, 3)  # (n, H, 52, 9)
        return np.clip(q[..., 4], 0, 40)
    run.cleanup = cleanup
    return run


def fit(methods):
    NEST.mkdir(exist_ok=True)
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    eye_fold = {eid: folds[e["pat"]] for eid, e in eyes.items()}
    samples = {k: (np.load(D.OUT / f"samples_k{k}.npz"), pd.read_csv(D.OUT / f"meta_k{k}.csv")) for k in D.KS}
    logp = RES / "posthoc_intervals_nested_runlog.csv"
    runlog = pd.read_csv(logp).to_dict("records") if logp.exists() else []
    for m in methods:
        for f in range(D.N_FOLDS):
            if all((NEST / f"k{k}__{m}__f{f}.npy").exists() for k in D.KS):
                print(f"{m} f={f}: 既にある", flush=True)
                continue
            out = {k: np.full(samples[k][0]["tgt"].shape, np.nan, np.float32) for k in D.KS}
            for g in range(D.N_FOLDS):
                if g == f:
                    continue
                t0 = time.time()
                ids = train_ids_excluding(eyes, folds, eye_fold, f, g)
                run = fit_predict(m, eyes, ids, seed_of(f, g), None)
                for k in D.KS:
                    z, meta = samples[k]
                    ix = (meta.fold == g).to_numpy()
                    tt = z["tt"][ix]
                    tt_f = np.where(np.isnan(tt), z["ht"][ix][:, -1:] + np.arange(1, 4)[None], tt)
                    p = run(z["hist"][ix], z["ht"][ix], tt_f)
                    p[np.isnan(tt)] = np.nan
                    out[k][ix] = p
                if hasattr(run, "cleanup"):
                    run.cleanup()
                del run
                try:
                    import torch; torch.cuda.empty_cache()
                except ImportError:
                    pass
                runlog.append(dict(method=m, f=f, g=g, seed=seed_of(f, g), train_eyes=len(ids), minutes=round((time.time() - t0) / 60, 1)))
                pd.DataFrame(runlog).to_csv(logp, index=False)
                print(f"{m} f={f} g={g} done ({runlog[-1]['minutes']} min)", flush=True)
            for k in D.KS:
                np.save(NEST / f"k{k}__{m}__f{f}.npy", out[k])


def load_nested(h):
    """先行き h の、手法ごとの (f → 入れ子の予測 (n, 52)) を k = 3〜10 で縦に並べる（v2_intervals.load と同じ行の順）"""
    res = {}
    for m in TRAINED:
        res[m] = {}
        for f in range(D.N_FOLDS):
            parts = []
            for k in D.KS:
                z = np.load(D.OUT / f"samples_k{k}.npz")
                ok = ~np.isnan(z["tt"][:, h - 1])
                parts.append(np.load(NEST / f"k{k}__{m}__f{f}.npy")[ok, h - 1].astype(np.float64))
            res[m][f] = np.concatenate(parts)
    return res


def calibrate_nested(y, yhat, nest, hm, fold, pat, alpha, stratified):
    """v2_intervals.calibrate と同じ。ただし校正の残差は y − nest[f]（入れ子のモデルの予測）"""
    import v2_intervals as I
    L, U = np.full(y.shape, np.nan), np.full(y.shape, np.nan)
    strata = I.sens_stratum(hm) if stratified else np.zeros(y.shape, int)
    log = []
    for f in np.unique(fold):
        ev, ca = fold == f, fold != f
        assert not (set(pat[ev]) & set(pat[ca]))
        nf = nest[int(f)]
        assert np.isnan(nf[ev]).all() and not np.isnan(nf[ca]).any(), "入れ子の予測の行が合わない"
        r = y[ca] - nf[ca]; s_ca = strata[ca]; s_ev = strata[ev]
        lo_ev, hi_ev = np.zeros(s_ev.shape), np.zeros(s_ev.shape)
        for s in np.unique(strata):
            lo, hi = I.offsets(r[s_ca == s], alpha)
            lo_ev[s_ev == s], hi_ev[s_ev == s] = lo, hi
            log.append(dict(fold=int(f), stratum=int(s), n_calib=int((s_ca == s).sum()), lower=lo, upper=hi))
        L[ev] = np.maximum(yhat[ev] + lo_ev, 0.0); U[ev] = yhat[ev] + hi_ev
    return L, U, log


def calibrate():
    import v2_intervals as I
    central, superior = I.location_attrs()
    overall, audit, offs, compare = [], [], [], []
    for h in D.HS:
        d = I.load(h); nest = load_nested(h)
        bt = I.Boot(d["pat"]); allm = np.ones(d["y"].shape, bool)
        res = {}
        for m in TRAINED:
            for kind in ("C1", "C2"):
                for a in I.LEVELS[kind]:
                    L, U, log = calibrate_nested(d["y"], d[m], nest[m], d["hm"], d["fold"], d["pat"], a, kind == "C2")
                    offs += [dict(h=h, method=m, interval=kind, level=1 - a, **r) for r in log]
                    res[(m, kind, a)] = I.point_metrics(d["y"], L, U, a)
        # 指数平滑化（学習しない手法なので (h) と同じ区間）との幅の比・区間スコアの差（v2_intervals と同じ計算）
        for kind in ("C1", "C2"):
            for a in I.LEVELS[kind]:
                L, U, _ = I.calibrate(d["y"], d[I.SES], d["hm"], d["fold"], d["pat"], a, kind == "C2")
                _, ws, ss = I.point_metrics(d["y"], L, U, a)
                es, _, _, bs = bt.ratio(ws, allm); essc, _, _, bssc = bt.ratio(ss, allm)
                for m in TRAINED:
                    _, w, sc = res[(m, kind, a)]
                    ew, _, _, bw = bt.ratio(w, allm); esc, _, _, bsc = bt.ratio(sc, allm)
                    r = bw / bs; dsc = bsc - bssc
                    compare.append(dict(h=h, method=m, interval=kind + "-nested", level=1 - a, width=ew, width_ses=es,
                                        width_ratio=ew / es, ratio_lo95=np.percentile(r, 2.5), ratio_hi95=np.percentile(r, 97.5),
                                        score=esc, score_ses=essc, score_diff=esc - essc,
                                        diff_lo95=np.percentile(dsc, 2.5), diff_hi95=np.percentile(dsc, 97.5)))
        for (m, kind, a), (cv, w, sc) in res.items():
            row = dict(h=h, method=m, interval=kind + "-nested", level=1 - a, n_points=int(allm.sum()), n_forecasts=len(d["y"]))
            for name, v in (("coverage", cv), ("width", w), ("score", sc)):
                e, lo, hi, _ = bt.ratio(v, allm)
                row.update({name: e, f"{name}_lo95": lo, f"{name}_hi95": hi})
            overall.append(row)
        if h == 1:
            n = len(d["y"])
            axes = {"sensitivity": [(lab, I.sens_stratum(d["hm"]) == i) for i, lab in enumerate(I.SENS_LABELS)],
                    "location": [("central 12", np.broadcast_to(central, (n, 52))), ("other 40", np.broadcast_to(~central, (n, 52))),
                                 ("superior", np.broadcast_to(superior, (n, 52))), ("inferior", np.broadcast_to(~superior, (n, 52)))],
                    "severity": [(s, np.repeat((d["sev"] == s)[:, None], 52, 1)) for s in ("early", "moderate", "advanced")],
                    "lead": [(lab, np.repeat(msk[:, None], 52, 1)) for lab, msk in
                             (("<1.5 y", d["lead"] < 1.5), ("1.5-2.5 y", (d["lead"] >= 1.5) & (d["lead"] < 2.5)), (">=2.5 y", d["lead"] >= 2.5))],
                    "k": [(lab, np.repeat(np.isin(d["k"], ks)[:, None], 52, 1)) for lab, ks in
                          (("3-4", (3, 4)), ("5-6", (5, 6)), ("7-10", (7, 8, 9, 10)))],
                    "target change": [("target <= input mean - 5 dB", d["y"] <= d["hm"] - 5)]}
            for axis, groups in axes.items():
                for lab, msk in groups:
                    msk = np.asarray(msk)
                    for (m, kind, a), (cv, w, sc) in res.items():
                        if a != 0.2:
                            continue
                        row = dict(axis=axis, stratum=lab, method=m, interval=kind + "-nested", n_points=int(msk.sum()),
                                   n_patients=int(len(np.unique(d["pat"][msk.any(1)]))))
                        for name, v in (("coverage", cv), ("width", w)):
                            e, lo, hi, _ = bt.ratio(v, msk)
                            row.update({name: e, f"{name}_lo95": lo, f"{name}_hi95": hi})
                        audit.append(row)
        print(f"h={h} done", flush=True)
    pd.DataFrame(overall).to_csv(RES / "posthoc_intervals_nested.csv", index=False)
    pd.DataFrame(audit).to_csv(RES / "posthoc_intervals_nested_audit.csv", index=False)
    pd.DataFrame(offs).to_csv(RES / "posthoc_intervals_nested_offsets.csv", index=False)
    pd.DataFrame(compare).to_csv(RES / "posthoc_intervals_nested_compare.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--methods", nargs="+", default=TRAINED)
    a = ap.parse_args()
    if a.fit:
        fit(a.methods)
    if a.calibrate:
        calibrate()
