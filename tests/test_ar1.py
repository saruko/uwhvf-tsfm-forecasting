"""
事後解析 (i)（analysis_plan_v2.md、2026-11-14）の AR(1) の単体テスト。
実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/tests/test_ar1.py
"""
import numpy as np
from scipy.optimize import minimize_scalar

import v2_ar1 as A
import v2_classical as C


def test_linear_input_equals_plr():
    rng = np.random.default_rng(0)
    n, k = 50, 5
    t = np.cumsum(rng.uniform(0.5, 1.5, (n, k)), 1)
    a, b = rng.uniform(20, 30, (n, 1, 3)), rng.uniform(-1, 0, (n, 1, 3))
    y = a + b * t[:, :, None]
    tt = t[:, -1:] + np.array([[1.0, 2.0, 3.0]])
    p, phi = A.ar1_forecast(t, y, tt)
    plr = C.simple_methods(np.repeat(y, 1, 2), t, tt)["PLR"]
    assert np.allclose(p, plr, atol=1e-8) and np.all(phi == 0)


def test_phi_recovered_on_long_series():
    rng = np.random.default_rng(1)
    for true in (-0.5, 0.0, 0.6):
        w = np.zeros((200, 400))
        w[:, 0] = rng.normal(0, 1 / np.sqrt(1 - true ** 2), 200)
        for s in range(1, 400):
            w[:, s] = true * w[:, s - 1] + rng.normal(0, 1, 200)
        est = A.phi_mle(w)
        assert abs(np.median(est) - true) < 0.03, (true, np.median(est))


def test_grid_matches_numerical_optimum():
    rng = np.random.default_rng(2)
    W = rng.normal(0, 1, (20, 6))
    est = A.phi_mle(W)
    for w, e in zip(W, est):
        def nll(f):
            S = (1 - f * f) * w[0] ** 2 + ((w[1:] - f * w[:-1]) ** 2).sum()
            return 0.5 * len(w) * np.log(S / len(w)) - 0.5 * np.log(1 - f * f)
        r = minimize_scalar(nll, bounds=(-0.999, 0.999), method="bounded", options={"xatol": 1e-7})
        assert abs(r.x - e) <= 0.0011 or nll(e) <= r.fun + 1e-9, (r.x, e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
