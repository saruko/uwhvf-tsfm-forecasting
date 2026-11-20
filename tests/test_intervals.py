"""
事後解析 (h)（analysis_plan_v2.md、2026-11-14）の予測区間の単体テスト。
実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/tests/test_intervals.py
"""
import numpy as np

import v2_intervals as I


def test_offsets_finite_sample_ranks():
    r = np.arange(1, 10, dtype=float)          # n = 9
    lo, hi = I.offsets(r, 0.2)                 # ⌊10 × 0.1⌋ = 1 番目、⌈10 × 0.9⌉ = 9 番目
    assert (lo, hi) == (1.0, 9.0)
    lo, hi = I.offsets(np.arange(1, 5, dtype=float), 0.2)   # n = 4：⌊0.5⌋ = 0 → −∞、⌈4.5⌉ = 5 > n → +∞
    assert lo == -np.inf and hi == np.inf


def synthetic(n=4000, seed=0):
    """入力の平均感度 hm が低い点ほど残差のばらつきが大きいデータ。予測は 30〜35 dB で、0 dB の床は効かない"""
    rng = np.random.default_rng(seed)
    pat = np.arange(n)
    fold = pat % 5
    hm = rng.uniform(0, 40, (n, 52))
    sd = np.where(hm < 15, 4.0, 1.0)
    yhat = rng.uniform(30, 35, (n, 52))
    y = yhat + rng.normal(0, 1, (n, 52)) * sd
    return y, yhat, hm, fold, pat


def test_c2_conditional_coverage_and_c1_miscoverage_by_stratum():
    y, yhat, hm, fold, pat = synthetic()
    s = I.sens_stratum(hm)
    for alpha in (0.2, 0.1):
        L, U, _ = I.calibrate(y, yhat, hm, fold, pat, alpha, stratified=True)
        cov = (y >= L) & (y <= U)
        for k in range(8):
            assert abs(cov[s == k].mean() - (1 - alpha)) < 0.02, (alpha, k, cov[s == k].mean())
        L, U, _ = I.calibrate(y, yhat, hm, fold, pat, alpha, stratified=False)
        cov = (y >= L) & (y <= U)
        assert abs(cov.mean() - (1 - alpha)) < 0.01
        assert cov[s <= 2].mean() < 1 - alpha - 0.1    # 全体一括では、ばらつきの大きい層が外れる


def test_c1_coverage_without_floor():
    """0 dB の床が効かない合成データ（すべて正）で、C1 の全体の被覆率が名目値に一致する"""
    rng = np.random.default_rng(1)
    n = 4000
    pat = np.arange(n); fold = pat % 5
    yhat = rng.uniform(20, 30, (n, 52)); hm = yhat
    y = yhat + rng.normal(0, 2, (n, 52))
    for alpha in (0.2, 0.1):
        L, U, _ = I.calibrate(y, yhat, hm, fold, pat, alpha, stratified=False)
        assert abs(((y >= L) & (y <= U)).mean() - (1 - alpha)) < 0.005


def test_patient_overlap_is_detected():
    y, yhat, hm, fold, pat = synthetic(200)
    pat = pat.copy(); pat[1] = pat[0]           # 患者 0 が分割 0 と 1 にまたがる
    try:
        I.calibrate(y, yhat, hm, fold, pat, 0.2, stratified=False)
    except AssertionError:
        return
    raise AssertionError("重複を検出しなかった")


def test_location_attrs():
    central, superior = I.location_attrs()
    assert central.sum() == 12 and superior.sum() == 26


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
