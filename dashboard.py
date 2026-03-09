import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Brooklyn Crash Injury Dashboard", layout="wide")

st.title("🚗 🗽🏙️🍎🚕 Brooklyn Crash Injury Prediction Dashboard")

# -------------------------
# LOAD DATA
# -------------------------

df = pd.read_csv("data/brooklyn_processed.csv")
df["CRASH DATE"] = pd.to_datetime(df["CRASH DATE"])

# -------------------------
# LOAD MODELS
# -------------------------

with open("models/trained_models.pkl","rb") as f:
    models = pickle.load(f)

knn = models["knn"]
svr = models["svr"]
dt = models["dt"]
stack = models["stack"]

# -------------------------
# SIDEBAR FILTERS
# -------------------------

st.sidebar.header("Filters")

start_date = st.sidebar.date_input(
    "Start date",
    df["CRASH DATE"].min()
)

end_date = st.sidebar.date_input(
    "End date",
    df["CRASH DATE"].max()
)

filtered = df[
    (df["CRASH DATE"] >= pd.to_datetime(start_date)) &
    (df["CRASH DATE"] <= pd.to_datetime(end_date))
]

# -------------------------
# DATASET OVERVIEW
# -------------------------

st.header("Dataset Overview")

col1,col2,col3 = st.columns(3)

col1.metric("Total Days", len(filtered))
col2.metric("Total Injuries", int(filtered["DAILY_INJURIES"].sum()))
col3.metric(
    "Average Injuries / Day",
    round(filtered["DAILY_INJURIES"].mean(),2)
)

# -------------------------
# BROOKLYN MAP
# -------------------------

st.header("Brooklyn Hospitals Map")

m = folium.Map(
    location=[40.65,-73.95],
    zoom_start=11
)

hospitals = [
("NYU Langone Hospital – Brooklyn",40.6457,-74.0203),
("Maimonides Medical Center",40.6397,-73.9989),
("NewYork-Presbyterian Brooklyn Methodist Hospital",40.6683,-73.9797)
]

for name,lat,lon in hospitals:

    folium.Marker(
        location=[lat,lon],
        popup=name,
        icon=folium.Icon(color="red",icon="plus")
    ).add_to(m)

st_folium(m,width=900,height=500)

# -------------------------
# DAILY INJURIES TREND
# -------------------------

st.header("Daily Injuries Over Time")

fig = px.line(
    filtered,
    x="CRASH DATE",
    y="DAILY_INJURIES"
)

st.plotly_chart(fig,use_container_width=True)

# -------------------------
# ROLLING TREND
# -------------------------

st.header("7-Day Rolling Injury Average")

filtered["rolling_avg"] = filtered["DAILY_INJURIES"].rolling(7).mean()

fig_roll = px.line(
    filtered,
    x="CRASH DATE",
    y="rolling_avg"
)

st.plotly_chart(fig_roll,use_container_width=True)

# -------------------------
# WEATHER VS INJURIES
# -------------------------

st.header("Temperature vs Injuries")

fig2 = px.scatter(
    filtered,
    x="DAILY_TEMP",
    y="DAILY_INJURIES",
    trendline="ols"
)

st.plotly_chart(fig2,use_container_width=True)

# -------------------------
# WEATHER INSIGHTS
# -------------------------

st.header("Weather Impact Insights")

hot_days = filtered[filtered["DAILY_TEMP"]>25]["DAILY_INJURIES"].mean()
cold_days = filtered[filtered["DAILY_TEMP"]<5]["DAILY_INJURIES"].mean()

col4,col5 = st.columns(2)

col4.metric("Avg Injuries on Hot Days", round(hot_days,2))
col5.metric("Avg Injuries on Cold Days", round(cold_days,2))

# -------------------------
# WEEKEND ANALYSIS
# -------------------------

st.header("Weekend vs Weekday Injuries")

fig3 = px.box(
    filtered,
    x="is_weekend",
    y="DAILY_INJURIES"
)

st.plotly_chart(fig3,use_container_width=True)

# -------------------------
# FEATURE CORRELATION
# -------------------------

st.header("Feature Correlation")

corr = filtered.corr(numeric_only=True)

fig4 = px.imshow(
    corr,
    aspect="auto",
    color_continuous_scale="RdBu"
)

st.plotly_chart(fig4,use_container_width=True)

# -------------------------
# MODEL COMPARISON
# -------------------------

st.header("Model Prediction Comparison")

y = df["DAILY_INJURIES"]
X = df.drop(columns=["CRASH DATE","DAILY_INJURIES"])

split = int(len(df)*0.8)

X_test = X.iloc[split:]
y_test = y.iloc[split:]

knn_pred = knn.predict(X_test)
svr_pred = svr.predict(X_test)
dt_pred = dt.predict(X_test)
stack_pred = stack.predict(X_test)

pred_df = pd.DataFrame({
    "Actual":y_test.values,
    "KNN":knn_pred,
    "SVR":svr_pred,
    "DecisionTree":dt_pred,
    "Stacked":stack_pred
})

fig5 = px.line(pred_df.head(150))

st.plotly_chart(fig5,use_container_width=True)

# -------------------------
# MODEL EXPLORER
# -------------------------

st.header("Explore Predictions")

model_choice = st.selectbox(
    "Select Model",
    ["KNN","SVR","Decision Tree","Stacked"]
)

if model_choice=="KNN":
    preds = knn_pred
elif model_choice=="SVR":
    preds = svr_pred
elif model_choice=="Decision Tree":
    preds = dt_pred
else:
    preds = stack_pred

pred_plot = pd.DataFrame({
    "Actual":y_test.values,
    "Predicted":preds
})

fig6 = px.line(pred_plot.head(200))

st.plotly_chart(fig6,use_container_width=True)

st.write("First predictions")

st.dataframe(pred_plot.head(20))

# -------------------------
# FUTURE PREDICTION TOOL
# -------------------------

st.header("Future Injury Prediction Simulator")

temp = st.slider("Temperature",-10,40,20)
precip = st.slider("Precipitation",0.0,50.0,5.0)
weekend = st.selectbox("Weekend?",[0,1])

future = pd.DataFrame({
    "DAILY_TEMP":[temp],
    "PRCP":[precip],
    "is_weekend":[weekend]
})

try:

    future_pred = stack.predict(future)[0]

    st.metric(
        "Predicted Daily Injuries",
        round(future_pred,2)
    )

except:

    st.warning("Feature mismatch with training data.")