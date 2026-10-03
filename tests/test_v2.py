"""
v2 コードの単体テスト（合成データ）。実行：python plan1/tests/test_v2.py（リポジトリの親ディレクトリから）
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v2_data as D
import v2_classical as C


def make_eyes(n_pat=50, n_visits=12, seed=0):
    rng = np.random.default_rng(seed)
    eyes = {}
    for p in range(n_pat):
        for side in ("L", "R"):
            t = np.cumsum(rng.uniform(0.5, 1.5, n_visits)); t -= t[0]
            slope = rng.normal(-0.4, 0.3, 52)
            sens = 25 + slope[None] * t[:, None] + rng.normal(0, 1, (n_visits, 52))
            eyes[f"{p}_{side}"] = dict(pat=p, times=t, sens=sens.astype(np.float32), age=60.0, sex="F",
                                       mtd=np.full(n_visits, -3.0, np.float32))
    return eyes


def test_ols_exact_on_linear():
    t = np.array([[0.0, 1.0, 2.5, 4.0]])
    y = 10 + (np.arange(52) - 20)[None, None, :] * 0.1 * t[:, :, None]
    b, tm, ym, sxx, s2 = C.ols(t, y)
    assert np.allclose(b[0], (np.arange(52) - 20) * 0.1, atol=1e-6)
    assert np.allclose(s2, 0, atol=1e-8)
    pred = ym[:, None, :] + b[:, None, :] * (np.array([[5.0]]) - tm)[:, :, None]
    assert np.allclose(pred[0, 0], 10 + (np.arange(52) - 20) * 0.1 * 5.0, atol=1e-5)


def test_plr_index_equals_plr_for_equal_spacing():
    rng = np.random.default_rng(1)
    hist = rng.normal(25, 2, (20, 5, 52)).astype(np.float32)
    ht = np.tile(np.arange(5, dtype=float), (20, 1))
    tt = np.tile(5.0 + np.arange(3), (20, 1))
    m = C.simple_methods(hist, ht, tt)
    assert np.allclose(m["PLR"], m["PLR_index"], atol=1e-4)


def test_drift_recovers_true_slope():
    eyes = {f"{p}": dict(pat=p, times=np.arange(12.0), sens=(30 - 0.5 * np.arange(12.0))[:, None].repeat(52, 1).astype(np.float32),
                         age=60.0, sex="F", mtd=np.zeros(12, np.float32)) for p in range(10)}
    d = C.fit_drift(eyes, list(eyes))
    assert np.allclose(d, -0.5, atol=1e-5)  # 完全な直線なら 目標 − 平均 = 傾き × Δt


def test_mixed_shrinks_to_population_when_tau_zero():
    rng = np.random.default_rng(2)
    hist = rng.normal(25, 2, (30, 4, 52)).astype(np.float32)
    ht = np.tile(np.arange(4, dtype=float), (30, 1))
    tt = np.full((30, 3), 5.0)
    mu = np.full(52, -0.3)
    p0 = C.predict_mixed(hist, ht, tt, mu, np.zeros(52), np.ones(52))
    expect = hist.mean(1)[:, None, :] + mu[None, None, :] * (tt - ht.mean(1, keepdims=True))[:, :, None]
    assert np.allclose(p0, expect, atol=1e-5)
    p_big = C.predict_mixed(hist, ht, tt, mu, np.full(52, 1e6), np.ones(52))  # 傾きをほぼ縮めない → PLR
    plr = C.simple_methods(hist, ht, tt)["PLR"]
    assert np.allclose(p_big, plr, atol=1e-2)


def test_folds_balanced_deterministic_and_patient_level():
    eyes = make_eyes()
    f1, f2 = D.assign_folds(eyes), D.assign_folds(eyes)
    assert f1 == f2
    counts = np.bincount(list(f1.values()), minlength=D.N_FOLDS)
    assert counts.max() - counts.min() <= 1
    for f in range(D.N_FOLDS):
        train = [e for e, v in eyes.items() if f1[v["pat"]] != f]
        D.assert_disjoint(eyes, train, f1, f)


def test_assert_disjoint_detects_leak():
    eyes = make_eyes(n_pat=10)
    folds = D.assign_folds(eyes)
    leaky = [e for e in eyes]  # 全眼を学習用にすると評価用の患者が混ざる
    try:
        D.assert_disjoint(eyes, leaky, folds, 0)
    except AssertionError:
        return
    raise AssertionError("リークを検出できなかった")


def test_eval_samples_and_training_windows():
    eyes = make_eyes(n_pat=5, n_visits=8)
    folds = D.assign_folds(eyes)
    hist, ht, tgt, tt, meta = D.eval_samples(eyes, folds, 4)
    e = eyes["0_L"]; i = list(meta.EyeID).index("0_L")
    assert np.array_equal(hist[i], e["sens"][:4]) and np.array_equal(tgt[i, 0], e["sens"][4]) and np.array_equal(tgt[i, 2], e["sens"][6])
    assert tt[i, 0] == e["times"][4]
    eyes5 = {"a": dict(eyes["0_L"], sens=eyes["0_L"]["sens"][:5], times=eyes["0_L"]["times"][:5], mtd=eyes["0_L"]["mtd"][:5])}
    _, _, tgt5, tt5, _ = D.eval_samples(eyes5, {0: 0}, 4)
    assert np.isnan(tt5[0, 1:]).all() and np.isnan(tgt5[0, 1:]).all()  # k+1 回しかない眼は h=1 のみ
    X, T, Y, TY, P = D.training_windows(eyes, ["0_L"], 4, 2)
    assert len(X) == 8 - 4 - 2 + 1
    assert np.array_equal(Y[0], e["sens"][5]) and TY[0] == e["times"][5]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
