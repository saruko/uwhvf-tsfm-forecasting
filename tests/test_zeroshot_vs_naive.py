"""
v2_zeroshot_vs_naive.py の単体テスト（合成データ）。差の向き、同等性の判定、k の等しい重みを、答えの分かる値で確かめる。
実行（作業ディレクトリは research_protocol_ML）：PYTHONPATH=plan1/src python plan1/tests/test_zeroshot_vs_naive.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import v2_data as D
import v2_zeroshot_vs_naive as V


def run():
    """k = 3 だけ予測が 9 倍多い。先頭の手法は k = 3 で +0.2、ほかの k で −0.2。2 番目は常に −0.05、残りは常に −0.3。"""
    ks = np.concatenate([np.full(900 if k == D.KS[0] else 100, k) for k in D.KS])
    meta = pd.DataFrame(dict(PatID=np.arange(len(ks)) % 200, k=ks))
    naive = np.full(len(ks), 3.0)
    err = {m: naive - 0.3 for m in V.ZS}
    err[V.ZS[0]] = naive + np.where(ks == D.KS[0], 0.2, -0.2)
    err[V.ZS[1]] = naive - 0.05
    err[V.NAIVE] = naive
    load, res = V.Q.load_h1, V.RES
    with tempfile.TemporaryDirectory() as td:
        V.Q.load_h1, V.RES = (lambda methods: (meta, {m: err[m] for m in methods}, None)), Path(td)
        try:
            V.main()
            return pd.read_csv(Path(td) / "posthoc_zeroshot_vs_naive.csv").set_index("method")
        finally:
            V.Q.load_h1, V.RES = load, res


def test_sign_margin_and_weighting():
    out = run()
    r = out.loc[V.ZS[2]]
    assert np.isclose(r["diff"], -0.3) and np.isclose(r["MAE_method"], 2.7) and np.isclose(r["MAE_naive"], 3.0) and r["hi95"] < 0
    assert bool(out.loc[V.ZS[1], "within_margin"]) and not bool(out.loc[V.ZS[2], "within_margin"])
    r, n = out.loc[V.ZS[0]], len(D.KS)
    m = 100 * (n - 1)
    assert np.isclose(r["diff"], (900 * 0.2 - m * 0.2) / (900 + m))
    assert np.isclose(r["kequal_diff"], (0.2 - 0.2 * (n - 1)) / n)
    assert r["kequal_lo95"] <= r["kequal_diff"] <= r["kequal_hi95"]


if __name__ == "__main__":
    test_sign_margin_and_weighting()
    print("OK")
