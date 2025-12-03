import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from utils import add_technical_indicators

# إعداد الصفحة
st.set_page_config(page_title="TASI AI Predictor", page_icon="📈", layout="wide")

# اختيار اللغة
language = st.sidebar.selectbox("اختر اللغة / Select Language", ["العربية", "English"])

# نصوص حسب اللغة
texts = {
    "العربية": {
        "title": "📈 TASI_AI_Predictor — نظام التنبؤ بالسوق السعودي",
        "description": "هذا التطبيق يستخدم نموذج تعلم آلي لتنبؤ أسعار مؤشر TASI.",
        "last_close": "📉 آخر سعر إغلاق",
        "next_pred": "🔮 التنبؤ للسعر القادم",
        "chart": "📊 مخطط أسعار TASI"
    },
    "English": {
        "title": "📈 TASI AI Predictor — Saudi Market TASI Forecast",
        "description": "This app uses ML to predict TASI index prices.",
        "last_close": "📉 Last Close Price",
        "next_pred": "🔮 Next Predicted Price",
        "chart": "📊 TASI Price Chart"
    }
}

t = texts[language]

st.title(t["title"])
st.write(t["description"])

# جلب بيانات TASI
tasi = yf.download("TASI.SR", period="5y", interval="1d")
df = add_technical_indicators(tasi.copy())

# عرض آخر 5 أيام
st.subheader("Data Preview")
st.dataframe(df.tail())

# إعداد نموذج RandomForest
features = ["rsi", "macd", "sma_20", "ema_20", "vol_change"]
X = df[features]
y = df["Close"]

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

# التنبؤ بالسعر القادم
future_pred = model.predict(X.tail(1))

st.subheader(t["last_close"])
st.write(float(df["Close"].tail(1)))

st.subheader(t["next_pred"])
st.write(float(future_pred))

# Dashboard - مخطط الأسعار والمؤشرات
st.subheader(t["chart"])
st.line_chart(df["Close"])

# عرض المؤشرات الفنية اختيارياً
if st.checkbox("عرض المؤشرات الفنية / Show Technical Indicators"):
    st.line_chart(df[["rsi", "macd", "sma_20", "ema_20"]])
