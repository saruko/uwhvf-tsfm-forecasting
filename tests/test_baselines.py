"""
ベースラインの単体テスト（合成データ）。実行：python plan1/tests/test_baselines.py
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline_models import run_locf, run_mean, run_ses, run_plr, run_shrunk_plr


def make_linear(n=200, k=4, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.uniform(0.5, 1.5, size=(n, k)), axis=1).astype(np.float32)
    slopes = rng.normal(-0.5, 0.5, size=(n, 52)).astype(np.float32)
    inter = rng.uniform(15, 30, size=(n, 52)).astype(np.float32)
    y = inter[:, None, :] + slopes[:, None, :] * times[:, :, None]
    y = y + rng.normal(0, noise, size=y.shape).astype(np.float32)
    t_tgt = times[:, -1] + 1.0
    truth = inter + slopes * t_tgt[:, None]
    return y.astype(np.float32), times, t_tgt, truth


def test_plr_exact_on_linear():
    y, t, tt, truth = make_linear()
    assert np.allclose(run_plr(y, t, tt, clip=False), truth, atol=1e-3)


def test_shrunk_plr_equals_plr_without_noise():
    y, t, tt, truth = make_linear()
    assert np.allclose(run_shrunk_plr(y, t, tt, clip=False), truth, atol=1e-2)


def test_shrunk_plr_shrinks_to_mean_when_pure_noise():
    rng = np.random.default_rng(1)
    t = np.tile(np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32), (300, 1))
    y = (20 + rng.normal(0, 2, size=(300, 4, 52))).astype(np.float32)
    pred = run_shrunk_plr(y, t, np.full(300, 4.0), clip=False)
    plr = run_plr(y, t, np.full(300, 4.0), clip=False)
    mean = run_mean(y)
    # 傾きが純粋なノイズなら、縮めた PLR は PLR より平均に近い
    assert np.abs(pred - mean).mean() < 0.5 * np.abs(plr - mean).mean()


def test_simple_baselines():
    y = np.arange(3 * 52, dtype=np.float32).reshape(1, 3, 52)
    assert np.allclose(run_locf(y), y[:, 2])
    assert np.allclose(run_mean(y), y.mean(axis=1))
    assert np.allclose(run_mean(y, last_n=2), y[:, 1:].mean(axis=1))
    # alpha=0.5: ((y0*0.5 + y1*0.5)*0.5 + y2*0.5)
    assert np.allclose(run_ses(y, 0.5), 0.25 * y[:, 0] + 0.25 * y[:, 1] + 0.5 * y[:, 2])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
