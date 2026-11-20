"""
事後解析（analysis_plan_v2.md の逸脱の記録、2026-11-14 の (h)「予測区間の校正と条件別の監査」。plan1.1 の統合）。
記述的、多重性の調整なし。保存済みの予測と分位点だけを使う（新しい学習・推論はしない）。

区間：N（基盤モデルの保存済みの 0.1 と 0.9 の分位点）、C1（全体一括の校正）、C2（入力の平均感度 8 層別の校正）。
校正：評価する分割ごとに、ほかの 4 分割の評価用群の残差（実測 − 予測、測定点ごと）を h ごとに k = 3〜10 まとめて並べ、
      ⌊(n+1)α/2⌋ 番目と ⌈(n+1)(1−α/2)⌉ 番目を下側・上側の補正にする。下限は 0 dB で切り、上限は切らない。

実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/src/v2_intervals.py
出力：plan1/results/v2/posthoc_intervals.csv（全体）、posthoc_intervals_audit.csv（条件別、1 回先・80%）、
      posthoc_intervals_compare.csv（指数平滑化との幅の比・区間スコアの差）、posthoc_intervals_offsets.csv（補正値）
"""
from pathlib import Path
import numpy as np
import pandas as pd

import v2_data as D
from v2_stats import PRED, RES, REF, N_BOOT

SES = "SES_a0.5"
FMS = ["chronos2-multi", "chronos2-multi-ft", "timesfm25-uni", "timesfm25-uni-ft5"]
METHODS = [REF, SES] + FMS
SENS_EDGES = [5, 10, 15, 20, 25, 30, 35]           # 8 層：< 5, 5–10, …, 30–35, ≥ 35 dB
SENS_LABELS = ["<5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", ">=35"]
COORD = Path("plan1/data/uwhvf_repo/CSV/Coord_242.csv")
LEVELS = {"N": (0.2,), "C1": (0.2, 0.1), "C2": (0.2, 0.1)}


def sens_stratum(m):
    return np.digitize(m, SENS_EDGES)            # 0..7


def offsets(r, alpha):
    """有限標本の補正つきの、残差の下側・上側の順位統計量"""
    r = np.sort(r[~np.isnan(r)])
    n = len(r)
    lo, hi = int(np.floor((n + 1) * alpha / 2)), int(np.ceil((n + 1) * (1 - alpha / 2)))
    return (r[lo - 1] if lo >= 1 else -np.inf), (r[hi - 1] if hi <= n else np.inf)


def calibrate(y, yhat, hm, fold, pat, alpha, stratified):
    """y, yhat, hm: (n, 52)。分割ごとに、ほかの分割の残差で補正した区間 (L, U) と補正値の記録を返す"""
    L, U = np.full(y.shape, np.nan), np.full(y.shape, np.nan)
    strata = sens_stratum(hm) if stratified else np.zeros(y.shape, int)
    log = []
    for f in np.unique(fold):
        ev, ca = fold == f, fold != f
        assert not (set(pat[ev]) & set(pat[ca])), "校正用と評価用で患者が重複している"
        r = (y[ca] - yhat[ca]); s_ca = strata[ca]; s_ev = strata[ev]
        lo_ev, hi_ev = np.zeros(s_ev.shape), np.zeros(s_ev.shape)
        for s in np.unique(strata):
            lo, hi = offsets(r[s_ca == s], alpha)
            lo_ev[s_ev == s], hi_ev[s_ev == s] = lo, hi
            log.append(dict(fold=int(f), stratum=int(s), n_calib=int((s_ca == s).sum()), lower=lo, upper=hi))
        L[ev] = np.maximum(yhat[ev] + lo_ev, 0.0); U[ev] = yhat[ev] + hi_ev
    return L, U, log


def load(h):
    """先行き h の評価用サンプルを k = 3〜10 で縦に並べる"""
    parts = []
    for k in D.KS:
        z = np.load(D.OUT / f"samples_k{k}.npz"); meta = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        ok = ~np.isnan(z["tt"][:, h - 1])
        p = dict(y=z["tgt"][ok, h - 1].astype(np.float64), hm=z["hist"][ok].mean(1).astype(np.float64),
                 fold=meta.fold.to_numpy()[ok], pat=meta.PatID.to_numpy()[ok], k=np.full(ok.sum(), k),
                 sev=meta.severity.to_numpy()[ok], lead=(z["tt"][ok, h - 1] - z["ht"][ok, -1]))
        for m in METHODS:
            p[m] = np.load(PRED / f"k{k}__{m}.npy")[ok, h - 1].astype(np.float64)
            assert not np.isnan(p[m]).any()
        for m in FMS:
            q = np.load(PRED / f"k{k}__{m}__q.npy")[ok, h - 1]
            p[m + "__lo"], p[m + "__hi"] = q[..., 0].astype(np.float64), q[..., 8].astype(np.float64)
        parts.append(p)
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def point_metrics(y, L, U, alpha):
    cover = (y >= L) & (y <= U)
    width = U - L
    score = width + (2 / alpha) * (np.maximum(L - y, 0) + np.maximum(y - U, 0))
    return cover.astype(float), width, score


class Boot:
    """患者単位のブートストラップ（測定点の値を患者ごとに合計し、比の推定量で再抽出）"""
    def __init__(self, pat):
        self.codes, self.idx = np.unique(pat, return_inverse=True)
        self.draws = np.random.default_rng(D.SEED).integers(0, len(self.codes), size=(N_BOOT, len(self.codes)))

    def sums(self, v, mask):
        """v, mask: (n, 52)。患者ごとの合計と点の数"""
        rows = np.repeat(self.idx[:, None], v.shape[1], 1)[mask]
        nc = len(self.codes)
        return np.bincount(rows, v[mask], nc), np.bincount(rows, None, nc)

    def ratio(self, v, mask):
        s, c = self.sums(v, mask)
        b = s[self.draws].sum(1) / c[self.draws].sum(1)
        return s.sum() / c.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5), b


def location_attrs():
    if not COORD.exists():
        raise FileNotFoundError(f"{COORD} がない（部位の層を作れない）")
    c = pd.read_csv(COORD)
    c = c[~c.LocID.isin([26, 35])].sort_values("LocID")
    assert c.LocID.tolist() == [int(s.split("_")[1]) for s in D.LOCS]
    central = (np.sqrt(c.X ** 2 + c.Y ** 2) <= 10).to_numpy()
    assert central.sum() == 12
    return central, (c.Y > 0).to_numpy()


def main():
    central, superior = location_attrs()
    overall, audit, compare, offs = [], [], [], []
    for h in D.HS:
        d = load(h)
        bt = Boot(d["pat"]); allm = np.ones(d["y"].shape, bool)
        res = {}
        for m in METHODS:
            for kind in ("N", "C1", "C2"):
                if kind == "N" and m not in FMS:
                    continue
                for a in LEVELS[kind]:
                    if kind == "N":
                        L, U = d[m + "__lo"], d[m + "__hi"]
                    else:
                        L, U, log = calibrate(d["y"], d[m], d["hm"], d["fold"], d["pat"], a, kind == "C2")
                        offs += [dict(h=h, method=m, interval=kind, level=1 - a, **r) for r in log]
                    res[(m, kind, a)] = point_metrics(d["y"], L, U, a)
        for (m, kind, a), (cv, w, sc) in res.items():
            row = dict(h=h, method=m, interval=kind, level=1 - a, n_points=int(allm.sum()), n_forecasts=len(d["y"]))
            for name, v in (("coverage", cv), ("width", w), ("score", sc)):
                e, lo, hi, _ = bt.ratio(v, allm)
                row.update({name: e, f"{name}_lo95": lo, f"{name}_hi95": hi})
            overall.append(row)
        # 指数平滑化との比較（同じ区間の種類・水準）
        for (m, kind, a), (cv, w, sc) in res.items():
            if kind == "N" or m == SES:
                continue
            _, ws, ss = res[(SES, kind, a)]
            ew, _, _, bw = bt.ratio(w, allm); es, _, _, bs = bt.ratio(ws, allm)
            r = bw / bs
            esc, _, _, bsc = bt.ratio(sc, allm); essc, _, _, bssc = bt.ratio(ss, allm)
            dsc = bsc - bssc
            compare.append(dict(h=h, method=m, interval=kind, level=1 - a, width=ew, width_ses=es, width_ratio=ew / es,
                                ratio_lo95=np.percentile(r, 2.5), ratio_hi95=np.percentile(r, 97.5),
                                score=esc, score_ses=essc, score_diff=esc - essc,
                                diff_lo95=np.percentile(dsc, 2.5), diff_hi95=np.percentile(dsc, 97.5)))
        if h != 1:
            continue
        # 条件別の監査（1 回先・80%）
        n = len(d["y"])
        axes = {"sensitivity": [(lab, sens_stratum(d["hm"]) == i) for i, lab in enumerate(SENS_LABELS)],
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
                    row = dict(axis=axis, stratum=lab, method=m, interval=kind, n_points=int(msk.sum()),
                               n_patients=int(len(np.unique(d["pat"][msk.any(1)]))))
                    for name, v in (("coverage", cv), ("width", w)):
                        e, lo, hi, _ = bt.ratio(v, msk)
                        row.update({name: e, f"{name}_lo95": lo, f"{name}_hi95": hi})
                    audit.append(row)
        print(f"h={h} done", flush=True)
    pd.DataFrame(overall).to_csv(RES / "posthoc_intervals.csv", index=False)
    pd.DataFrame(audit).to_csv(RES / "posthoc_intervals_audit.csv", index=False)
    pd.DataFrame(compare).to_csv(RES / "posthoc_intervals_compare.csv", index=False)
    pd.DataFrame(offs).to_csv(RES / "posthoc_intervals_offsets.csv", index=False)


if __name__ == "__main__":
    main()
