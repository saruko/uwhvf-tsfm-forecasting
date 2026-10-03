"""
計画書 plan1_v2 の手順2：追加コホートの眼数を数える（解析は行わない）

- 長系列（k=8, 10）で次回検査（h=1）が存在する眼数
- 長期予測：最初の k 回（k=3,4,5）を入力とし、入力最終検査から 2〜3 年後・4〜5 年後の窓に検査がある眼数
  （窓内に複数あれば窓の中心に最も近い 1 回を目標とする。窓の幅を広げた場合も併記する）
- 判定：200 眼未満は「参考」扱い（計画書 4 章）

実行：リポジトリ直下（plan1 の 1 つ上）から  plan1/.venv/Scripts/python plan1/src/v2_step2_cohort_counts.py
"""
from pathlib import Path
import pandas as pd
from v2_data import load_eyes

OUT = Path("plan1/results/v2/step2_cohort_counts.csv")
MIN_EYES = 200
WINDOWS = {"2-3y": (2.0, 3.0), "4-5y": (4.0, 5.0), "1.5-3.5y(wide)": (1.5, 3.5), "3.5-5.5y(wide)": (3.5, 5.5)}


def main():
    eyes = load_eyes()
    rows = []
    for k in (8, 10):
        sel = [e for e in eyes.values() if len(e["times"]) >= k + 1]
        rows.append(dict(cohort=f"long_series_k{k}_next", k=k, window="next visit", eyes=len(sel),
                         patients=len({e["pat"] for e in sel})))
    for k in (3, 4, 5):
        for name, (lo, hi) in WINDOWS.items():
            sel = []
            for e in eyes.values():
                if len(e["times"]) < k + 1:
                    continue
                dt = e["times"][k:] - e["times"][k - 1]
                if ((dt >= lo) & (dt <= hi)).any():
                    sel.append(e)
            rows.append(dict(cohort=f"long_horizon_k{k}", k=k, window=name, eyes=len(sel),
                             patients=len({e["pat"] for e in sel})))
    df = pd.DataFrame(rows)
    df["status"] = ["primary-eligible" if n >= MIN_EYES else "reference-only (<200)" for n in df["eyes"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"eyes total: {len(eyes)}, tests total: {sum(len(e['times']) for e in eyes.values())}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
