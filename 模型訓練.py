# -*- coding: utf-8 -*-
"""
咖啡豆進口單價：線性迴歸、決策樹迴歸
  Y = 進口單價（美元/公斤）；X = 期貨_落後1月、合理價缺口、匯率_上月
  資料清理：刪除初步值，再用 Tukey 盒鬚圖法刪除離群值（Y 或任一特徵超出範圍就刪掉那個月）
  資料分割：train_test_split，80% 訓練、20% 測試，random_state=42
資料：../咖啡進口量_每月_2003-2026.csv（關務署進口、紐約期貨、央行匯率）
輸出：模型.pkl（兩個模型與評估結果，給 app.py 用）
用法：python 模型訓練.py
"""
import joblib
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

資料夾 = Path(__file__).resolve().parent
檔名 = "咖啡進口量_每月_2003-2026.csv"
資料檔 = 資料夾.parent / 檔名 if (資料夾.parent / 檔名).exists() else 資料夾 / 檔名   # 放到網路上時，用同資料夾的檔案
特徵 = ["期貨_落後1月", "合理價缺口", "匯率_上月"]


def 讀取資料():
    """讀 CSV、算出 3 個特徵；最後多一列是資料檔的下一個月（只有特徵，沒有實際單價）"""
    df = pd.read_csv(資料檔, encoding="utf-8-sig")
    df = df.rename(columns={"進口單價_美元每公斤": "進口單價", "咖啡期貨月平均_美分每磅": "期貨", "美元兌台幣月平均": "匯率"})
    df["日期"] = pd.to_datetime(dict(year=df["年"], month=df["月"], day=1))
    df = df[["日期", "進口單價", "期貨", "匯率", "初步值"]].sort_values("日期").reset_index(drop=True)
    df.loc[len(df), "日期"] = df["日期"].iloc[-1] + pd.DateOffset(months=1)

    期貨公斤 = df["期貨"] * 0.0220462                                    # 美分/磅 → 美元/公斤
    前5月期貨 = (期貨公斤.shift(1) + 期貨公斤.shift(2) + 期貨公斤.shift(3) + 期貨公斤.shift(4) + 期貨公斤.shift(5)) / 5
    倍數 = df["進口單價"] / 期貨公斤
    平常倍數 = sum(倍數.shift(k) for k in range(1, 13)) / 12              # 前 12 個月平均
    df["上月單價"] = df["進口單價"].shift(1)
    df["合理價"] = 前5月期貨 * 平常倍數
    df["期貨_落後1月"] = df["期貨"].shift(1)
    df["合理價缺口"] = df["合理價"] / df["上月單價"] - 1
    df["匯率_上月"] = df["匯率"].shift(1)
    return df.dropna(subset=特徵).reset_index(drop=True)


def 找離群值(df):
    """Tukey 盒鬚圖法：低於 Q1-1.5×IQR 或高於 Q3+1.5×IQR"""
    欄 = df[["進口單價"] + 特徵]
    q1, q3 = 欄.quantile(0.25), 欄.quantile(0.75)
    iqr = q3 - q1
    return (欄 < q1 - 1.5 * iqr) | (欄 > q3 + 1.5 * iqr)


def 評估(y, 預測):
    mse = mean_squared_error(y, 預測)
    return {"R²": r2_score(y, 預測), "MSE": mse, "RMSE": mse ** 0.5}


if __name__ == "__main__":
    df = 讀取資料()
    可用 = df[df["進口單價"].notna() & (df["初步值"] != "是")]
    離群 = 找離群值(可用)
    print("離群值", 離群.sum().to_dict(), "刪除", int(離群.any(axis=1).sum()), "個月")
    離群月 = list(可用.index[離群.any(axis=1)])
    可用 = 可用.drop(離群月)
    x_train, x_test, y_train, y_test = train_test_split(可用[特徵], 可用["進口單價"], test_size=0.2, random_state=42)
    模型 = {"線性迴歸": LinearRegression().fit(x_train, y_train),
          "決策樹迴歸": DecisionTreeRegressor(max_depth=3, random_state=42).fit(x_train, y_train)}
    成績 = {名: 評估(y_test, m.predict(x_test)) for 名, m in 模型.items()}
    成績["對照：上月單價"] = 評估(y_test, 可用.loc[x_test.index, "上月單價"])
    表 = pd.DataFrame(成績).T
    print(f"可用 {len(可用)} 個月（{可用['日期'].min():%Y/%m}–{可用['日期'].max():%Y/%m}），訓練 {len(x_train)}、測試 {len(x_test)}")
    print(表.round(3).to_string())
    print("訓練 R²", {名: round(m.score(x_train, y_train), 3) for 名, m in 模型.items()})
    print("截距", round(模型["線性迴歸"].intercept_, 4), "係數", dict(zip(特徵, 模型["線性迴歸"].coef_.round(5))))
    joblib.dump({"模型": 模型, "成績": 表, "測試": list(x_test.index), "離群": 離群月}, 資料夾 / "模型.pkl")
    print("已存檔 模型.pkl")
