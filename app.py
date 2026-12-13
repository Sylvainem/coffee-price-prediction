# -*- coding: utf-8 -*-
"""
咖啡單價預測系統（Streamlit 查詢頁面）
先執行 python 模型訓練.py 產生 模型.pkl，再執行 streamlit run app.py
"""
import joblib

import pandas as pd
import streamlit as st

from 模型訓練 import 特徵, 讀取資料, 資料夾

st.set_page_config(page_title="咖啡單價預測系統", page_icon="☕", layout="wide")
st.header("☕ 咖啡單價預測系統")

檔 = joblib.load(資料夾 / "模型.pkl")
線性, 樹 = 檔["模型"]["線性迴歸"], 檔["模型"]["決策樹迴歸"]

df = 讀取資料()
df["月份"] = df["日期"].dt.strftime("%Y/%m")
df["線性迴歸"] = 線性.predict(df[特徵])
df["決策樹"] = 樹.predict(df[特徵])
最新 = df.iloc[-1]

左, 右 = st.columns([1, 2])

# ---------------------------------------------------------------- 1. 查詢預測單價
with 左.container(border=True, height="stretch"):
    st.subheader("查詢預測單價")
    月份 = st.selectbox("選擇月份（最上面是最新預測）", df["月份"][::-1])
    r = df[df["月份"] == 月份].iloc[0]
    st.metric("線性迴歸預測（美元/公斤）", f"{r['線性迴歸']:.2f}")
    a, b = st.columns(2)
    有實際 = pd.notna(r["進口單價"])
    a.metric("實際單價", f"{r['進口單價']:.2f}" if 有實際 else "尚未匯入")
    b.metric("決策樹預測", f"{r['決策樹']:.2f}")
    a.metric("上月單價", f"{r['上月單價']:.2f}")
    b.metric("預測誤差", f"{r['線性迴歸'] - r['進口單價']:+.2f}" if 有實際 else "—")
    if not 有實際:
        st.caption("最新預測，還沒有實際單價")
    elif r["初步值"] == "是":
        st.caption("實際單價是初步值，沒有放進模型")
    elif r.name in 檔["離群"]:
        st.caption("這個月是離群值，沒有放進模型")
    else:
        st.caption("這個月是測試資料" if r.name in 檔["測試"] else "這個月是訓練資料，模型已經看過")

# ---------------------------------------------------------------- 2. 走勢圖
with 右.container(border=True, height="stretch"):
    st.subheader("每月實際與預測")
    圖 = df.set_index("日期")[["進口單價", "線性迴歸", "決策樹"]].rename(columns={"進口單價": "實際單價"})
    起 = st.slider("開始年份（模型用 2004/01–2024/12 的資料）", 2004, 2026, 2021)
    st.line_chart(圖[圖.index.year >= 起], color=["#3E2723", "#D2762B", "#A89F98"], y_label="美元/公斤", height=300)


左, 右 = st.columns(2)

# ---------------------------------------------------------------- 3. 試算
with 左.container(border=True, height="stretch"):
    st.subheader("試算：改變條件，單價會變多少？")
    期貨 = st.slider("上月期貨（美分/磅）", 60.0, 420.0, float(round(最新["期貨_落後1月"], 1)), 0.1)
    甲, 乙 = st.columns(2)
    缺口 = 甲.slider("合理價缺口（%）", -25.0, 40.0, float(round(最新["合理價缺口"] * 100, 1)), 0.1)
    匯率 = 乙.slider("上月匯率（台幣/美元）", 27.0, 35.0, float(round(最新["匯率_上月"], 2)), 0.01)
    條件 = pd.DataFrame([[期貨, 缺口 / 100, 匯率]], columns=特徵)
    st.metric("試算單價（美元/公斤）", f"{線性.predict(條件)[0]:.2f}")

# ---------------------------------------------------------------- 4. 模型評估
with 右.container(border=True, height="stretch"):
    st.subheader("查看模型評估")
    st.table(檔["成績"].loc[["線性迴歸", "決策樹迴歸"]].map("{:.3f}".format))
    st.caption("R² 越接近 1 越好；MSE、RMSE 越小越好。隨機抽出 20% 測試，共 51 個月。")

st.caption("資料來源：財政部關務署（貨品號列 0901）、紐約咖啡期貨 KC=F、中央銀行。結果僅供參考。")
