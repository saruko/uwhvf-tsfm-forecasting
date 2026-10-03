"""
長期予測（事後解析）の共通部品。numpy だけに依存する（GPU 環境でも読み込める）。
設計は analysis_plan_v2.md の「逸脱の記録」（長期予測）を参照。
"""
from pathlib import Path
import numpy as np

OUT = Path("plan1/data/processed/v2/longhorizon")
STEP = 0.5  # 方法 B の格子の刻み（年）
WINDOWS = {"2-3y": (2.0, 3.0), "4-5y": (4.0, 5.0)}
KS = (3, 4, 5)


def select_target(times, k, lo, hi):
    """最後の入力（k 番目）から lo〜hi 年後の窓にある検査のうち、窓の中心に最も近い 1 回の位置（times の添字）。なければ None。
    同じ距離なら早い方。"""
    dt = times[k:] - times[k - 1]
    ok = np.where((dt >= lo) & (dt <= hi))[0]
    if len(ok) == 0:
        return None
    return k + int(ok[np.argmin(np.abs(dt[ok] - (lo + hi) / 2))])


def grid_times(ht):
    """方法 B の格子：最後の入力の時刻から 0.5 年刻みで過去へ遡る（最初の入力以降）。昇順で返す。"""
    n = int(np.floor((ht[-1] - ht[0]) / STEP + 1e-9)) + 1
    return ht[-1] - STEP * np.arange(n)[::-1]


def resample(hist, ht):
    """hist (k, 52) を格子へ線形補間する。返り値：(L, 52)、格子の時刻。格子の最後は最後の入力の値に一致する。"""
    g = grid_times(ht)
    idx = np.clip(np.searchsorted(ht, g, side="right") - 1, 0, len(ht) - 2)
    w = np.clip((g - ht[idx]) / np.maximum(ht[idx + 1] - ht[idx], 1e-9), 0.0, 1.0)
    return ((1 - w)[:, None] * hist[idx] + w[:, None] * hist[idx + 1]).astype(np.float32), g


def read_steps(forecast, pos):
    """forecast (N, H, ...)：最後の入力の 1〜H ステップ先。pos (N,)：読み取る位置（ステップ単位、1 以上、小数可）。
    隣り合うステップの線形補間で (N, ...) を返す。"""
    lo = np.floor(pos + 1e-9).astype(int)
    frac = pos - lo
    hi = np.minimum(lo + 1, forecast.shape[1])
    hi = np.where(frac < 1e-9, lo, hi)
    n = np.arange(len(pos))
    shape = (-1,) + (1,) * (forecast.ndim - 2)
    return (1 - frac).reshape(shape) * forecast[n, lo - 1] + frac.reshape(shape) * forecast[n, hi - 1]
