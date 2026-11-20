"""
探索的解析 (q)（analysis_plan_v2.md の逸脱の記録、2026-11-14 21:41）：公開データの眼の数の数え直し。
元論文（Montesano ら 2022）は 7,248 眼、補足資料と公開リポジトリの README は 7,428 眼。違いがどこで生じるかを調べる。
実行（作業ディレクトリは research_protocol_ML）：~/.venvs/research_ML_plan1/Scripts/python.exe plan1/src/v2_count_eyes.py
"""
import pandas as pd

import v2_data as D


def main():
    df = pd.read_csv(D.CSV)
    print("列:", [c for c in df.columns if not c.startswith(("Sens_", "TD_", "PD_"))])
    print("検査:", len(df), "患者:", df.PatID.nunique())
    print("Eye の値:", df.Eye.value_counts(dropna=False).to_dict())
    eyes = df.groupby(["PatID", "Eye"]).size()
    print("患者×眼の組:", len(eyes), "／ 検査 1 回だけの眼:", int((eyes == 1).sum()))
    print("両眼の患者:", int((df.groupby("PatID").Eye.nunique() == 2).sum()), "片眼の患者:", int((df.groupby("PatID").Eye.nunique() == 1).sum()))
    dup = df.duplicated(["PatID", "Eye", "FieldN"]).sum()
    print("PatID・Eye・FieldN の重複:", int(dup))
    for c in ("FieldN", "Age", "Time_from_Baseline"):
        if c in df:
            print(c, "の欠測:", int(df[c].isna().sum()))
    # 7248 と 7428 の差は 180。差が 180 になる数え方を探す
    for lab, n in (("2 回以上の眼", int((eyes >= 2).sum())), ("3 回以上の眼", int((eyes >= 3).sum())),
                   ("FieldN が 1 から始まる眼", int((df.groupby(['PatID', 'Eye']).FieldN.min() == 1).sum()))):
        print(f"{lab}: {n}（7,428 との差 {7428 - n}、7,248 との差 {n - 7248}）")


if __name__ == "__main__":
    main()
