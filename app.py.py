import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------- 1. Загрузка и подготовка данных ----------
@st.cache_data
def load_and_train():
    df = pd.read_csv("DATAset.csv")

    # Целевая переменная: 1 = Completed, 0 = Cancelled
    df["target"] = df["Order Status"].apply(lambda x: 1 if x == "Completed" else 0)

    # Выбираем признаки
    feature_cols = [
        "Age", "Gender", "Loyalty Member", "Product Type",
        "Rating", "Payment Method", "Quantity",
        "Total Price", "Shipping Type", "Add-on Total"
    ]

    X = df[feature_cols].copy()
    y = df["target"].copy()

    # Разделяем на категориальные и числовые
    categorical_cols = ["Gender", "Loyalty Member", "Product Type",
                        "Payment Method", "Shipping Type"]
    numerical_cols = ["Age", "Rating", "Quantity", "Total Price", "Add-on Total"]

    # Препроцессор
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )

    # Модель
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)

    # Сохраняем модель (один раз)
    joblib.dump(model, "purchase_model.joblib")

    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc, df

# ---------- 2. Streamlit-интерфейс ----------
st.set_page_config(page_title="Predict Purchase Success", layout="centered")
st.title("🛒 Прогноз успешности покупки")
st.markdown("Введите параметры заказа — модель вернёт **1** (успешно) или **0** (неуспешно).")

# Обучаем модель при первом запуске
try:
    model, accuracy, df = load_and_train()
    st.success(f"Модель обучена. Точность на тесте: {accuracy:.2%}")
except Exception as e:
    st.error(f"Ошибка загрузки данных или обучения: {e}")
    st.stop()

# ---------- 3. Поля ввода ----------
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Возраст", min_value=18, max_value=100, value=35)
        gender = st.selectbox("Пол", ["Male", "Female"])
        loyalty = st.selectbox("Лояльный клиент", ["Yes", "No"])
        product_type = st.selectbox(
            "Тип продукта",
            ["Smartphone", "Tablet", "Laptop", "Smartwatch"]
        )
        rating = st.number_input("Рейтинг", min_value=1, max_value=5, value=3)

    with col2:
        payment = st.selectbox(
            "Способ оплаты",
            ["Credit Card", "Debit Card", "Paypal", "Cash"]
        )
        quantity = st.number_input("Количество", min_value=1, max_value=20, value=1)
        total_price = st.number_input("Общая цена", min_value=0.0, value=100.0, step=10.0)
        shipping = st.selectbox("Тип доставки", ["Standard", "Express", "Overnight"])
        addon_total = st.number_input("Стоимость дополнений", min_value=0.0, value=0.0, step=5.0)

    submitted = st.form_submit_button("Предсказать")

if submitted:
    input_df = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Loyalty Member": loyalty,
        "Product Type": product_type,
        "Rating": rating,
        "Payment Method": payment,
        "Quantity": quantity,
        "Total Price": total_price,
        "Shipping Type": shipping,
        "Add-on Total": addon_total
    }])

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    st.subheader("Результат")
    if prediction == 1:
        st.success(f"✅ Успешная покупка (1). Вероятность: {proba:.1%}")
    else:
        st.error(f"❌ Неуспешная покупка (0). Вероятность успеха: {proba:.1%}")