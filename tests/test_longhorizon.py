"""
長期予測（事後解析）の単体テスト（合成データ）。実行：python plan1/tests/test_longhorizon.py（リポジトリの親ディレクトリから）
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v2_lh_common as L


def test_select_target_picks_closest_to_window_center():
    t = np.array([0, 1, 2, 3, 4, 5.4, 6.1, 7.0, 9.3])
    j = L.select_target(t, 5, 2.0, 3.0)   # 最後の入力 = t[4] = 4。dt = 1.4, 2.1, 3.0, 5.3 → 2〜3 年は 2.1 と 3.0、中心 2.5 に近いのは 2.1
    assert j == 6
    assert L.select_target(t, 5, 4.0, 5.0) is None  # 5.3 は 4〜5 年の外


def test_select_target_tie_goes_to_earlier_and_ignores_inputs():
    t = np.array([0.0, 1.0, 2.0, 4.25, 4.75])   # k=3：dt = 2.25, 2.75。中心 2.5 からの距離が等しい（2 進数で正確）
    assert L.select_target(t, 3, 2.0, 3.0) == 3
    assert L.select_target(np.array([0, 1, 2.0]), 3, 2.0, 3.0) is None  # 入力だけの眼


def test_select_target_never_uses_input_visits():
    t = np.array([0, 1, 2, 3, 4.0, 5.0])  # k=5：入力は t[0..4]。目標は t[5] 以降だけ
    j = L.select_target(t, 5, 0.0, 10.0)
    assert j == 5


def test_grid_ends_at_last_input_and_spacing():
    ht = np.array([0.0, 0.9, 2.2, 3.1, 4.3])
    g = L.grid_times(ht)
    assert g[-1] == ht[-1] and np.allclose(np.diff(g), L.STEP)
    assert g[0] >= ht[0] - 1e-9 and g[0] - L.STEP < ht[0]


def test_resample_exact_for_linear_series():
    ht = np.array([0.0, 0.9, 2.2, 3.1, 4.3])
    slope = np.linspace(-1, 1, 52)
    hist = (20 + slope[None] * ht[:, None]).astype(np.float32)
    r, g = L.resample(hist, ht)
    assert np.allclose(r, 20 + slope[None] * g[:, None], atol=1e-4)
    assert np.allclose(r[-1], hist[-1])


def test_read_steps_matches_target_date():
    """読み取り位置 pos = (目標の時刻 − 最後の入力の時刻) / 0.5 が、予測ステップ j の時刻 = 最後の入力 + 0.5 j と一致する"""
    n, H = 4, 12
    forecast = np.arange(1, H + 1, dtype=float)[None, :, None] * np.ones((n, 1, 3))  # ステップ j の値 = j
    t_last = np.array([3.0, 2.5, 4.0, 3.3]); t_tgt = np.array([5.5, 5.5, 8.5, 5.9])
    pos = (t_tgt - t_last) / L.STEP
    got = L.read_steps(forecast, pos)[:, 0]
    assert np.allclose(got, pos)                   # 値 = ステップ番号なので、読み取った値は位置そのもの
    assert np.allclose(L.STEP * got + t_last, t_tgt)  # 読み取った位置の時刻が目標の検査日に一致


def test_read_steps_integer_position_at_last_step():
    forecast = np.arange(1, 6, dtype=float)[None, :, None]
    assert np.allclose(L.read_steps(forecast, np.array([5.0])), 5.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
