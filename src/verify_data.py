"""
UWHVF データセットの整合性検証および基本統計スクリプト
"""
import json
import os
import sys
from pathlib import Path
import numpy as np

def verify_uwhvf():
    json_path = Path("plan1/data/uwhvf_repo/alldata.json")
    if not json_path.exists():
        print(f"Error: {json_path} does not exist", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. ヘッダー統計の確認
    pts_hdr = data.get("pts")
    eyes_hdr = data.get("eyes")
    hvfs_hdr = data.get("hvfs")
    coords = data.get("coords", [])

    print(f"[Header] Patients: {pts_hdr}, Eyes: {eyes_hdr}, HVFs: {hvfs_hdr}, Coords count: {len(coords)}")

    # 2. 実際の内容の走査
    patient_dict = data.get("data", {})
    actual_pts = len(patient_dict)
    actual_eyes = 0
    actual_hvfs = 0

    eye_series_lens = []
    intervals_years = []

    # 盲点判定・座標確認用
    # coordsの形式: [{"x": int, "y": int, "index": int}]
    blind_spot_indices = []
    for c in coords:
        if c.get("x") == 15 and abs(c.get("y", 0)) == 3:
            blind_spot_indices.append(c.get("index"))

    print(f"Detected blind spot indices in 54 points: {blind_spot_indices}")

    for pid, pdata in patient_dict.items():
        for eye_key in ["R", "L"]:
            if eye_key in pdata:
                actual_eyes += 1
                tests = pdata[eye_key]
                n_tests = len(tests)
                actual_hvfs += n_tests
                eye_series_lens.append(n_tests)

                # 検査間隔の計算 (ageの差)
                if n_tests >= 2:
                    ages = [t["age"] for t in tests]
                    diffs = np.diff(ages)
                    intervals_years.extend(diffs)

    print(f"[Actual] Patients: {actual_pts}, Eyes: {actual_eyes}, HVFs: {actual_hvfs}")

    eye_series_lens = np.array(eye_series_lens)
    intervals_years = np.array(intervals_years)

    print("\n--- 1眼あたりの検査回数分布 ---")
    for thresh in [1, 2, 3, 4, 5, 6, 8, 10]:
        count = np.sum(eye_series_lens >= thresh)
        pct = count / actual_eyes * 100
        print(f">= {thresh:2d} 回: {count:5d} 眼 ({pct:5.1f}%)")

    print("\n--- 検査間隔（年）統計（2回以上の検査間） ---")
    print(f"中央値: {np.median(intervals_years):.2f} 年")
    print(f"25% - 75%: {np.percentile(intervals_years, 25):.2f} - {np.percentile(intervals_years, 75):.2f} 年")
    print(f"最小: {np.min(intervals_years):.4f}, 最大: {np.max(intervals_years):.2f} 年")

    # 包含基準（k >= 4, 5, 6）の選定根拠データ
    print("\n--- 研究プロトコル包含基準ごとのサンプル規模 ---")
    for k in [4, 5, 6]:
        n_eligible = np.sum(eye_series_lens >= k)
        print(f"k >= {k} (過去{k-1}回で次回予測): {n_eligible} 眼")

if __name__ == "__main__":
    verify_uwhvf()
