import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_lifestyle_100k.csv"
CLUSTER_MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"
RF_MODEL_PATH = BASE_DIR / "models" / "rf.pickle.gz"


st.set_page_config(
    page_title="Student Lifestyle Analysis",
    layout="wide",
    page_icon="🎓",
)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    with open(CLUSTER_MODEL_PATH, "rb") as f:
        cluster_data = pickle.load(f)

    with gzip.open(RF_MODEL_PATH, "rb") as f:
        rf_model = pickle.load(f)

    return cluster_data, rf_model


df = load_dataset()

try:
    cluster_data, rf = load_models()
    scaler = cluster_data["scaler"]
    kmeans = cluster_data["kmeans"]
except Exception as exc:
    st.error(f"모델 파일을 찾거나 읽을 수 없습니다: {exc}")
    st.stop()


cluster_descriptions = {
    0: {"name": "Low Energy Type", "desc": "Low physical activity and low vitality", "icon": "🏠"},
    1: {"name": "High Achiever Type", "desc": "Well balanced in study, health, and mental condition", "icon": "🌟"},
    2: {"name": "Burnout Type", "desc": "High stress and severe fatigue risk", "icon": "🔥"},
    3: {"name": "Highly Active Type", "desc": "High activity level but potential academic imbalance", "icon": "⚽"},
}


num_cols = [
    "Age",
    "CGPA",
    "Sleep_Duration",
    "Study_Hours",
    "Social_Media_Hours",
    "Physical_Activity",
    "Stress_Level",
]
bin_cols = ["Gender"]
cat_cols = ["Department"]

rf_scaler = StandardScaler().fit(df[num_cols])
rf_bin = OneHotEncoder(sparse_output=False, drop="first").fit(df[bin_cols])
rf_cat = OneHotEncoder(sparse_output=False).fit(df[cat_cols])


st.title("Student Lifestyle + Depression Risk Analysis")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("sex", ["Female", "Male"])
    dept = st.selectbox("Department", sorted(df["Department"].unique()))
    age = st.slider("Age", 17, 30, 21)
    cgpa = st.slider("CGPA", 0.0, 4.0, 3.0, 0.1)

with col2:
    sleep = st.slider("Sleep", 0.0, 12.0, 7.0, 0.5)
    study = st.slider("Study", 0.0, 12.0, 4.0, 0.5)
    social = st.slider("SNS", 0.0, 10.0, 2.0, 0.5)
    activity = st.slider("Activity", 0, 100, 50)
    stress = st.slider("Stress", 0, 10, 5)


if st.button("Analyze"):
    nums = np.array([[age, cgpa, sleep, study, social, activity, stress]])
    scaled = scaler.transform(nums)

    gender_val = 1 if gender == "Male" else 0
    cluster_input = np.concatenate([scaled, [[gender_val]]], axis=1)
    cluster = int(kmeans.predict(cluster_input)[0])
    info = cluster_descriptions.get(cluster, cluster_descriptions[0])

    row = pd.DataFrame(
        [
            {
                "Age": age,
                "CGPA": cgpa,
                "Sleep_Duration": sleep,
                "Study_Hours": study,
                "Social_Media_Hours": social,
                "Physical_Activity": activity,
                "Stress_Level": stress,
                "Gender": gender,
                "Department": dept,
            }
        ]
    )

    x_num = rf_scaler.transform(row[num_cols])
    x_bin = rf_bin.transform(row[bin_cols])
    x_cat = rf_cat.transform(row[cat_cols])
    rf_input = np.concatenate([x_num, x_bin, x_cat], axis=1)

    prob = float(rf.predict_proba(rf_input)[0, 1])

    left, right = st.columns(2)

    with left:
        st.subheader("Student Type")
        st.markdown(f"### {info['icon']} {info['name']}")
        st.info(info["desc"])

    with right:
        st.subheader("Depression Risk")
        st.metric("Risk Probability", f"{prob * 100:.1f}%")

        if prob < 0.2:
            st.markdown("## 🙂")
            st.success("Safe")
        elif prob < 0.5:
            st.markdown("## 😐")
            st.warning("Needs Attention")
        elif prob < 0.8:
            st.markdown("## 😟")
            st.warning("Needs Attention")
        else:
            st.markdown("## 🚨")
            st.error("High Risk Group")
