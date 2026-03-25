import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🩺",
    layout="wide"
)

# ==========================
# LOAD MODELS
# ==========================
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
rf_model = pickle.load(open("rf_model.pkl", "rb"))

# ==========================
# TITLE
# ==========================
st.markdown("<h1 style='text-align: center;'>🩺 Diabetes Prediction System</h1>", unsafe_allow_html=True)
st.markdown("---")

# ==========================
# LAYOUT (2 COLUMNS)
# ==========================
col1, col2 = st.columns(2)

with col1:
    st.subheader("🧾 Patient Details")

    preg = st.number_input("Pregnancies", 0, 20)
    glucose = st.number_input("Glucose", 0, 200)
    bp = st.number_input("Blood Pressure", 0, 150)
    skin = st.number_input("Skin Thickness", 0, 100)

with col2:
    st.subheader("📊 Health Metrics")

    insulin = st.number_input("Insulin", 0, 900)
    bmi = st.number_input("BMI", 0.0, 70.0)
    dpf = st.number_input("DPF", 0.0, 3.0)
    age = st.number_input("Age", 1, 120)

st.markdown("---")

# ==========================
# PREDICTION BUTTON
# ==========================
if st.button("🔍 Predict", use_container_width=True):

    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)

    diabetic_prob = prob[0][1]
    non_diabetic_prob = prob[0][0]

    # ==========================
    # RESULT CARD
    # ==========================
    st.subheader("🧠 Prediction Result")

    if prediction[0] == 1:
        st.markdown(
            f"""
            <div style='padding:20px; border-radius:10px; background-color:#ff4b4b; color:white; text-align:center;'>
                <h2>⚠️ Diabetic</h2>
                <h3>Risk: {diabetic_prob*100:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style='padding:20px; border-radius:10px; background-color:#2ecc71; color:white; text-align:center;'>
                <h2>✅ Not Diabetic</h2>
                <h3>Confidence: {non_diabetic_prob*100:.2f}%</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ==========================
    # RISK LEVEL
    # ==========================
    st.subheader("📊 Risk Level")

    if diabetic_prob < 0.3:
        st.success("🟢 Low Risk")
    elif diabetic_prob < 0.7:
        st.warning("🟡 Medium Risk")
    else:
        st.error("🔴 High Risk")

    # ==========================
    # PROGRESS BAR
    # ==========================
    st.progress(float(diabetic_prob))

    # ==========================
    # PROBABILITY CHART
    # ==========================
    st.subheader("📈 Prediction Probability")

    fig = plt.figure()
    plt.bar(["Not Diabetic", "Diabetic"], prob[0])
    plt.title("Prediction Confidence")
    st.pyplot(fig)

    # ==========================
    # FEATURE IMPORTANCE
    # ==========================
    st.subheader("🔥 Feature Importance")

    features = ["Preg", "Glucose", "BP", "Skin", "Insulin", "BMI", "DPF", "Age"]
    importance = rf_model.feature_importances_

    df_imp = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(df_imp.set_index("Feature"))

    # ==========================
    # TOP FEATURES
    # ==========================
    st.subheader("🚀 Key Factors")

    for i in range(3):
        st.write(f"{i+1}. {df_imp.iloc[i]['Feature']}")