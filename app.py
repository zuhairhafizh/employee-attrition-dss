import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
page_title="Employee Attrition DSS",
page_icon="📊",
layout="wide"
)

model = joblib.load("attrition_model.pkl")

df = pd.read_csv("HR-Employee-Attrition.csv")

st.title("📊 Employee Attrition Prediction DSS")

st.markdown("""

Smart Decision Support System for Employee Attrition Prediction

Dashboard ini digunakan untuk:

memprediksi kemungkinan resign
menganalisis employee risk
membantu HR decision making
""")

st.divider()

total_employee = len(df)

attrition_rate = (
(df["Attrition"] == "Yes").mean() * 100
)

avg_income = df["MonthlyIncome"].mean()

avg_age = df["Age"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
"👨‍💼 Total Employee",
total_employee
)

col2.metric(
"⚠️ Attrition Rate",
f"{attrition_rate:.2f}%"
)

col3.metric(
"💰 Avg Income",
f"${avg_income:,.0f}"
)

col4.metric(
"🎂 Avg Age",
f"{avg_age:.0f} Years"
)

st.divider()

st.sidebar.title("📌 Filter Dashboard")

department = st.sidebar.multiselect(
"Department",
options=df["Department"].unique(),
default=df["Department"].unique()
)

filtered_df = df[
df["Department"].isin(department)
]

chart1, chart2 = st.columns(2)
st.subheader("📌 Attrition by Department")

fig1 = px.histogram(
    filtered_df,
    x="Department",
    color="Attrition",
    barmode="group",
    template="plotly_dark"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

st.subheader("📌 Age Distribution")

fig2 = px.histogram(
    filtered_df,
    x="Age",
    nbins=20,
    template="plotly_dark"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

chart3, chart4 = st.columns(2)

st.subheader("📌 Overtime vs Attrition")

fig3 = px.histogram(
    filtered_df,
    x="OverTime",
    color="Attrition",
    barmode="group",
    template="plotly_dark"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

st.subheader("📌 Job Satisfaction")

fig4 = px.box(
    filtered_df,
    x="Attrition",
    y="JobSatisfaction",
    color="Attrition",
    template="plotly_dark"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

st.divider()

st.subheader("📂 Dataset Preview")

st.dataframe(
filtered_df,
use_container_width=True
)

st.divider()

st.header("🤖 Employee Attrition Prediction")

left, right = st.columns(2)
with left:
    age = st.slider("Age", 18, 60, 30)

daily_rate = st.number_input(
    "DailyRate",
    value=800
)

distance = st.slider(
    "DistanceFromHome",
    1,
    30,
    5
)

education = st.slider(
    "Education",
    1,
    5,
    3
)

environment = st.slider(
    "EnvironmentSatisfaction",
    1,
    4,
    2
)

hourly_rate = st.number_input(
    "HourlyRate",
    value=65
)

job_involvement = st.slider(
    "JobInvolvement",
    1,
    4,
    2
)

job_level = st.slider(
    "JobLevel",
    1,
    5,
    2
)

job_satisfaction = st.slider(
    "JobSatisfaction",
    1,
    4,
    2
)

monthly_income = st.number_input(
    "MonthlyIncome",
    value=5000
)

monthly_rate = st.number_input(
    "MonthlyRate",
    value=15000
)
with right:
  num_companies = st.slider(
    "NumCompaniesWorked",
    0,
    10,
    2
)

percent_salary = st.slider(
    "PercentSalaryHike",
    0,
    30,
    15
)

performance = st.slider(
    "PerformanceRating",
    1,
    4,
    3
)

relationship = st.slider(
    "RelationshipSatisfaction",
    1,
    4,
    2
)

stock = st.slider(
    "StockOptionLevel",
    0,
    3,
    1
)

total_years = st.slider(
    "TotalWorkingYears",
    0,
    40,
    10
)

training = st.slider(
    "TrainingTimesLastYear",
    0,
    10,
    3
)

work_life = st.slider(
    "WorkLifeBalance",
    1,
    4,
    2
)

years_company = st.slider(
    "YearsAtCompany",
    0,
    40,
    5
)

years_role = st.slider(
    "YearsInCurrentRole",
    0,
    20,
    3
)

years_promo = st.slider(
    "YearsSinceLastPromotion",
    0,
    15,
    1
)

years_manager = st.slider(
    "YearsWithCurrManager",
    0,
    20,
    3
)
input_data = pd.DataFrame([[
age,
daily_rate,
distance,
education,
environment,
hourly_rate,
job_involvement,
job_level,
job_satisfaction,
monthly_income,
monthly_rate,
num_companies,
percent_salary,
performance,
relationship,
stock,
total_years,
training,
work_life,
years_company,
years_role,
years_promo,
years_manager,
1,
0,
1,
0,
1,
0,
1,
0,
1,
0,
1
]])

# =========================================================
# PREDICTION
# =========================================================

if st.button("🔮 Predict Attrition"):

    prediction = model.predict(input_data)[0]

    if prediction == 1:

        st.error(
            "⚠️ Employee Berpotensi Resign"
        )

    else:

        st.success(
            "✅ Employee Cenderung Bertahan"
        )

st.divider()

st.caption("Developed using Streamlit")