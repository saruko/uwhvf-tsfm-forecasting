"""
将来の課題：Moirai 2.0 (Salesforce/moirai-2.0-R-small) の微調整（Fine-Tuning）プロトコル

【未実装】学習ループは実装していない。実行すると学習用データの構築までを確認し、NotImplementedError を出す。
研究計画時点で公式の簡便な微調整 API があったのは Chronos-2 のみで、Moirai 2.0 の微調整は今後の課題である。
実装する場合は Chronos-2 と同じ条件（5 分割、学習用群の眼の全経過、1,000 ステップ、学習率 1e-5）に揃える。
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import v2_data as D


class VisualFieldTimeSeriesDataset(Dataset):
    """視野時系列データセット（眼ごとの 52 点感度時系列）。窓の位置は seed 付きの乱数で決める。"""
    def __init__(self, eyes, train_ids, min_length=6, h=3, seed=D.SEED):
        self.series = [eyes[e]["sens"].astype(np.float32) for e in train_ids if len(eyes[e]["times"]) >= min_length]
        self.h = h
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.series)

    def __getitem__(self, idx):
        s = self.series[idx]
        split = int(self.rng.integers(3, len(s) - self.h + 1))  # 入力は最低 3 回
        return torch.tensor(s[:split]), torch.tensor(s[split:split + self.h])


def collate_lists(batch):
    """入力の長さが異なるため、テンソルに積まずリストのまま返す"""
    return [b[0] for b in batch], [b[1] for b in batch]


def train_moirai_fold(fold=0, batch_size=32):
    eyes = D.load_eyes()
    folds = D.assign_folds(eyes)
    train_ids = [e for e, v in eyes.items() if folds[v["pat"]] != fold]
    dataset = VisualFieldTimeSeriesDataset(eyes, train_ids)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_lists)
    print(f"fold {fold}: 学習用の系列 {len(dataset)} 本、バッチ数 {len(loader)}")
    raise NotImplementedError("Moirai 2.0 (uni2ts.model.moirai2) の微調整ループは未実装")


if __name__ == "__main__":
    train_moirai_fold(fold=0)
