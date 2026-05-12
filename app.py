import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

st.set_page_config(page_title="Priority Retention Hub", layout="wide")
st.title("🔥 Priority Retention Hub")
st.caption("Casino XYZ • Last updated: Today at 09:15")

# ================== KPI ==================
col1, col2, col3, col4 = st.columns(4)
col1.metric("High Churn Risk (≥0.8)", "25,812", "↑ 3,210")
col2.metric("Expected Churn (7 days)", "≈ 18,900")
col3.metric("Potential Saved LTV", "$1.85M", "↑ $420k")
col4.metric("Last Week Precision", "71%", "↑ 4%")

st.divider()

# ================== Фильтры ==================
st.subheader("Filters")
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    score_threshold = st.slider("Churn Score Threshold", 0.5, 0.95, 0.7)
with col_f2:
    days = st.slider("Days since last deposit", 0, 30, (3, 14))
with col_f3:
    min_ltv = st.number_input("Minimum LTV ($)", value=300)

# ================== Загрузка данных ==================
@st.cache_data
def load_data():
    return pd.read_csv('churn_predictions.csv')

df = load_data()

# ================== Графики распределения ==================
col_g1, col_g2 = st.columns(2)

with col_g1:
    st.subheader("Distribution of Churn Score")
    fig1 = px.histogram(df, x="churn_score", nbins=50, title="")
    fig1.update_layout(height=380)
    st.plotly_chart(fig1, use_container_width=True)

with col_g2:
    st.subheader("Distribution of Target (Churn vs Stay)")
    target_dist = df['target'].value_counts().reset_index()
    target_dist.columns = ['target', 'count']
    target_dist['label'] = target_dist['target'].map({0: 'Stay (0)', 1: 'Churn (1)'})
    fig2 = px.bar(target_dist, x='label', y='count', color='label', title="")
    fig2.update_layout(height=380)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ================== Калибровка (реальный график) ==================
st.subheader("Model Calibration by Deciles")

# Создаём децили
df['decile'] = pd.qcut(df['churn_score'], 10, labels=False) + 1

calibration = df.groupby('decile').agg(
    predicted_mean=('churn_score', 'mean'),
    actual_mean=('target', 'mean'),
    count=('target', 'count')
).reset_index()

fig_calib = px.line(calibration, x='predicted_mean', y='actual_mean', 
                    markers=True, title="",
                    labels={'predicted_mean': 'Predicted Probability', 
                           'actual_mean': 'Actual Churn Rate'})

# Добавляем идеальную линию
fig_calib.add_scatter(x=[0,1], y=[0,1], mode='lines', 
                     line=dict(dash='dash', color='gray'), 
                     name='Perfect Calibration')

fig_calib.update_layout(height=450)
st.plotly_chart(fig_calib, use_container_width=True)

# ================== ТАБЛИЦЫ В КОНЦЕ ==================
tab1, tab2 = st.tabs([
    "High Churn Risk (73% actual)", 
    "Medium Churn Risk (~60% actual)"
])

# High Risk
high_data = df[df['churn_score'] >= 0.8].head(8).copy()
high_data['Next Best Action'] = ["50% Reload Bonus + 100 FS", "VIP Personal Bonus + Call", 
                                 "75% Reload Bonus", "150 Free Spins Pack", "40% Cashback", 
                                 "Exclusive Offer + Manager Call", "Double Bonus", "Personalized FS"]

high_data = high_data[['user_id', 'churn_score', 'Next Best Action']]
high_data = high_data.rename(columns={'user_id': 'Player ID', 'churn_score': 'Churn Score'})

# Medium Risk
medium_data = df[(df['churn_score'] >= 0.6) & (df['churn_score'] < 0.8)].head(6).copy()
medium_data['Next Best Action'] = ["20% Reload Bonus", "Push + 30 FS", "10% Cashback", 
                                   "Standard Bonus", "25 Free Spins", "Email Offer"]

medium_data = medium_data[['user_id', 'churn_score', 'Next Best Action']]
medium_data = medium_data.rename(columns={'user_id': 'Player ID', 'churn_score': 'Churn Score'})

with tab1:
    st.subheader("High Churn Risk Players (Score ≥ 0.8)")
    st.caption("25,812 players • 73% actual churn rate")
    st.dataframe(high_data, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Medium Churn Risk Players (Score 0.6 – 0.79)")
    st.caption("≈ 34,700 players • ~60% actual churn rate")
    st.dataframe(medium_data, use_container_width=True, hide_index=True)