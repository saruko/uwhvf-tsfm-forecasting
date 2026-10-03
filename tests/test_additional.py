"""査読対応の事後解析 (a)〜(d) の単体テスト（analysis_plan_v2.md の 2026-10-03 の項）"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v2_data as D          # noqa: E402
import v2_additional as A    # noqa: E402
import v2_rolling_eval as R  # noqa: E402


def test_rolling_start0_matches_main_samples():
    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    for k in (3, 5):
        hist, ht, tgt, tt, meta = R.rolling_samples(eyes, folds, k, min_start=0)
        first = meta.start.to_numpy() == 0
        z = np.load(D.OUT / f"samples_k{k}.npz"); m0 = pd.read_csv(D.OUT / f"meta_k{k}.csv")
        assert (meta.EyeID[first].to_numpy() == m0.EyeID.to_numpy()).all()
        assert np.array_equal(hist[first], z["hist"]) and np.array_equal(ht[first], z["ht"])
        assert np.array_equal(tgt[first], z["tgt"][:, 0]) and np.array_equal(tt[first], z["tt"][:, 0])
        assert (meta.fold[first].to_numpy() == m0.fold.to_numpy()).all()


def test_rolling_windows_are_consecutive():
    eyes = D.load_eyes(); folds = D.assign_folds(eyes)
    hist, ht, tgt, tt, meta = R.rolling_samples(eyes, folds, 3, min_start=1)
    assert (meta.start >= 1).all()
    r = meta.iloc[len(meta) // 2]; e = eyes[r.EyeID]
    s = int(r.start)
    assert np.array_equal(hist[len(meta) // 2], e["sens"][s:s + 3]) and np.array_equal(tgt[len(meta) // 2], e["sens"][s + 3])


def test_macro_boot_equals_mean_of_k_means():
    rng = np.random.default_rng(0)
    pats = {3: rng.integers(0, 50, 200), 4: rng.integers(0, 50, 120)}
    diffs = {k: rng.normal(size=len(p)) for k, p in pats.items()}
    r = A.boot_macro(diffs, pats)
    assert abs(r["diff"] - np.mean([diffs[3].mean(), diffs[4].mean()])) < 1e-12
    assert r["lo95"] < r["diff"] < r["hi95"]


def test_margin_classification():
    r = pd.Series(dict(lo90=-0.06, hi90=-0.02, lo95=-0.07, hi95=-0.01))
    assert A.classify(r, 0.1) == "equivalent"
    r = pd.Series(dict(lo90=0.25, hi90=0.3, lo95=0.24, hi95=0.31))
    assert A.classify(r, 0.1) == "worse_beyond_margin" and A.classify(r, 0.5) == "equivalent"


def test_blind_drift_offset():
    assert A.idx_target_offset(3, 1) == 2.0 and A.idx_target_offset(10, 3) == 7.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
