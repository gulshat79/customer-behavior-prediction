import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Прогноз поведения клиентов", page_icon="📊", layout="wide")
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
DATA_PATH = ROOT / "customer_data.csv"
METRICS_PATH = ROOT / "model_comparison.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

st.title("Прогнозирование целевого поведения клиентов")
st.caption("Учебный прототип системы поддержки управленческих решений на основе машинного обучения.")
data = load_data()
model = load_model()

tab1, tab2, tab3 = st.tabs(["Обзор данных", "Прогноз клиента", "Оценка моделей"])
with tab1:
    st.subheader("Паспорт набора данных")
    c1,c2,c3 = st.columns(3)
    c1.metric("Количество записей", f"{len(data):,}".replace(",", " "))
    c2.metric("Класс target = 1", f"{(data.target == 1).sum():,}".replace(",", " "))
    c3.metric("Класс target = 0", f"{(data.target == 0).sum():,}".replace(",", " "))
    st.write("Цель: оценить вероятность класса target = 1 по доступной истории клиента. Значение target=1 трактуется как положительный целевой класс исходного набора данных; точная бизнес-семантика класса в переданном CSV не расшифрована.")
    st.subheader("Распределение целевой переменной")
    counts = data["target"].value_counts().sort_index().rename(index={0:"Класс 0",1:"Класс 1"})
    st.bar_chart(counts)
    st.subheader("Распределение признаков")
    feature_cols = [c for c in data.columns if c not in ["customer_id","target"] and data[c].nunique() > 1]
    if feature_cols:
        chosen = st.selectbox("Выберите признак", feature_cols)
        st.bar_chart(data[chosen].value_counts().sort_index())
    st.subheader("Первые строки")
    st.dataframe(data.head(20), use_container_width=True)

with tab2:
    st.subheader("Индивидуальный прогноз")
    st.info("Введите характеристики клиента. Прогноз является оценкой модели, а не гарантией будущего поведения.")
    numeric_features = [c for c in data.columns if c not in ["customer_id","target"] and data[c].nunique() > 1]
    inputs = {}
    cols = st.columns(2)
    for i, col in enumerate(numeric_features):
        lo = float(data[col].min())
        hi = float(data[col].max())
        med = float(data[col].median())
        step = 1.0 if float(data[col].dropna().round().nunique()) < 30 else 0.1
        with cols[i % 2]:
            inputs[col] = st.number_input(col, min_value=lo, max_value=hi, value=med, step=step)
    if st.button("Рассчитать прогноз", type="primary"):
        row = pd.DataFrame([inputs], columns=numeric_features)
        probability = float(model.predict_proba(row)[0,1])
        prediction = int(probability >= 0.5)
        st.metric("Вероятность класса 1", f"{probability:.1%}")
        st.write("**Результат модели:**", "Класс 1" if prediction else "Класс 0")
        st.progress(min(max(probability,0.0),1.0))
        st.caption("Порог классификации по умолчанию — 0,5. Решение о реальных действиях следует принимать с учётом качества модели и проверки бизнес-смысла target.")

with tab3:
    st.subheader("Сравнение алгоритмов")
    metrics = pd.read_csv(METRICS_PATH)
    st.dataframe(metrics.style.format({c:"{:.3f}" for c in metrics.columns if c != "Модель"}), use_container_width=True)
    st.write("Метрики рассчитаны на отложенной тестовой выборке (20%, stratify, random_state=42).")
    st.warning("Качество на тестовой выборке невысокое. Модель предназначена для учебной демонстрации и не должна использоваться для автоматических решений без дополнительной проверки данных, бизнес-смысла целевого класса и улучшения качества.")
