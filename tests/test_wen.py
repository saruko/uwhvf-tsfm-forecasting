"""事後解析 (k)：Wen らの CascadeNet-5 の再実装の確認（格子の配置、盲点、出力の形、損失）"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import v2_wen as W  # noqa: E402


def test_grid():
    rr, cc, mask = W.grid_index()
    assert len(rr) == 52 and mask.sum() == 52
    assert len(set(zip(rr.tolist(), cc.tolist()))) == 52          # 重なりなし
    pos = [(r, c0 + j) for r, (n, c0) in enumerate(W.ROWS) for j in range(n)]
    assert pos[25] == (3, 7) and pos[34] == (4, 7)                 # 盲点（Sens_26、35）は中央 2 行の耳側
    assert mask[3, 7] == 0 and mask[4, 7] == 0
    assert mask[0].sum() == 4 and mask[3].sum() == 8               # 上端 4 点、中央の行は 9 点から盲点を除く


def test_to_grid_roundtrip():
    s = np.arange(52, dtype=np.float32)[None] + 1
    x = W.to_grid(s, np.array([1.5]), np.array([60.0]))
    assert x.shape == (1, 3, 8, 9)
    assert np.array_equal(x[0, 0, W.RR, W.CC], s[0])
    assert x[0, 0].sum() == s.sum() and np.all(x[0, 1] == 1.5) and np.all(x[0, 2] == 60.0)


def test_model_and_loss():
    m = W.CascadeNet().eval()
    assert sum(isinstance(b, W.Block) for b in m.blocks) == 15
    out = m(torch.zeros(2, 3, 8, 9))
    assert out.shape == (2, 8, 9)
    y = torch.zeros(2, 8, 9); p = torch.ones(2, 8, 9) * 2
    assert abs(W.masked_mae(p, y).item() - 2.0) < 1e-6           # 格子の外は損失に入らない
