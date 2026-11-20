"""
事後解析（analysis_plan_v2.md の逸脱の記録、2026-11-14）の単体テスト。
実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/tests/test_posthoc_1114.py
"""
import numpy as np

import v2_data as D
from v2_posthoc_1114 import auc_stratified
from v2_md_progression import auc


def toy_eyes():
    rng = np.random.default_rng(0)
    eyes = {}
    for i, n in enumerate([3, 5, 8, 12]):
        eyes[f"e{i}"] = dict(pat=i, times=np.cumsum(rng.uniform(0.5, 1.5, n)), sens=rng.uniform(0, 35, (n, 52)).astype(np.float32))
    return eyes


def test_first_only_matches_first_k():
    eyes = toy_eyes()
    for k in (3, 5):
        for h in (1, 3):
            X, T, Y, TY, P = D.training_windows(eyes, list(eyes), k, h, first_only=True)
            ok = [e for e in eyes if len(eyes[e]["times"]) >= k + h]
            assert len(X) == len(ok)
            for x, t, y, e in zip(X, T, Y, ok):
                assert np.array_equal(x, eyes[e]["sens"][:k]) and np.array_equal(t, eyes[e]["times"][:k])
                assert np.array_equal(y, eyes[e]["sens"][k + h - 1])


def test_default_unchanged():
    eyes = toy_eyes()
    X, *_ = D.training_windows(eyes, list(eyes), 3, 1)
    assert len(X) == sum(max(len(e["times"]) - 3, 0) for e in eyes.values())


def test_stratified_auc_is_pair_weighted_mean():
    rng = np.random.default_rng(1)
    k = np.repeat([3, 4, 5], [50, 80, 120])
    y = (rng.uniform(size=k.size) < np.where(k == 5, 0.6, 0.3)).astype(int)
    s = rng.normal(size=k.size) + y
    w = np.array([y[k == v].sum() * (1 - y[k == v]).sum() for v in (3, 4, 5)])
    a = np.array([auc(y[k == v], s[k == v]) for v in (3, 4, 5)])
    assert abs(auc_stratified(y, s, k) - (w * a).sum() / w.sum()) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
