import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Cardiovascular Risk Predictor", page_icon="❤️", layout="centered")
model = joblib.load('heart_disease_pipeline.joblib')

st.title("❤️ Cardiovascular Risk Stratification System")
st.write("Adjust patient clinical vitals below to estimate heart disease risk using the tuned Gradient Boosting pipeline.")

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 20, 90, 55)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain Type", ["ASY", "NAP", "ATA", "TA"], help="ASY: Asymptomatic, NAP: Non-Anginal, ATA: Atypical Angina, TA: Typical Angina")
    resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 130)
    cholesterol = st.slider("Cholesterol (mg/dl)", 100, 500, 220)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

with col2:
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.slider("Max Heart Rate Achieved", 60, 210, 140)
    ex_angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
    oldpeak = st.slider("Oldpeak (ST Depression)", -2.0, 6.0, 1.0, step=0.1)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict Risk", type="primary"):
    input_df = pd.DataFrame([{
        'Age': age, 'Sex': sex, 'ChestPainType': chest_pain, 'RestingBP': resting_bp,
        'Cholesterol': cholesterol, 'FastingBS': fasting_bs, 'RestingECG': resting_ecg,
        'MaxHR': max_hr, 'ExerciseAngina': ex_angina, 'Oldpeak': oldpeak, 'ST_Slope': st_slope
    }])
    
    prob = model.predict_proba(input_df)[0][1]
    st.divider()
    if prob >= 0.35:
        st.error(f"⚠️ **HIGH CARDIOVASCULAR RISK ({prob*100:.1f}%)** — Exceeds clinical screening threshold (35%).")
    else:
        st.success(f"✅ **LOW CARDIOVASCULAR RISK ({prob*100:.1f}%)** — Below clinical screening threshold (35%).")