import datetime as dt
import json

import joblib
import pandas as pd
import streamlit as st

import train
from src.model import (METRICS_PATH, MODEL_PATH, RAIN, SKY, SNOW, VISIBILITY, load_data,
                       make_row, predict_bikes, solar_lookup)

st.set_page_config(page_title="Seoul Bike Demand", page_icon="🚲", layout="centered",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"]{display:none}
.result{border-radius:14px;padding:1.5rem 1.8rem;margin:1rem 0;color:#fff;
        background:linear-gradient(135deg,#0f766e,#14b8a6)}
.result .big{font-size:3rem;font-weight:700;line-height:1.1}
.result .sub{opacity:.92}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        with st.spinner("Getting things ready for the first time..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_support():
    stats = json.loads(METRICS_PATH.read_text())
    return stats, solar_lookup(load_data())


def hour_label(h):
    return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"


model = get_model()
stats, lookup = get_support()
q = stats["demand_quantiles"]
mae = stats["test"]["mae"]

st.title("🚲 Seoul Bike Demand")
st.write("Tell us the day and the weather. We will estimate how many bikes will be rented "
         "in that hour.")

with st.form("form"):
    st.subheader("When")
    c1, c2, c3 = st.columns([2, 2, 1.4])
    date = c1.date_input("Date", dt.date.today())
    hour = c2.selectbox("Hour of the day", list(range(24)), index=8, format_func=hour_label)
    holiday = c3.checkbox("Public holiday")

    st.subheader("Weather")
    c4, c5, c6 = st.columns(3)
    temp = c4.number_input("Temperature (°C)", -20.0, 42.0, 18.0, step=0.5)
    humidity = c5.number_input("Humidity (%)", 0, 100, 55)
    wind = c6.number_input("Wind speed (m/s)", 0.0, 12.0, 1.5, step=0.1)

    c7, c8 = st.columns(2)
    sky = c7.radio("Sky", list(SKY), horizontal=True)
    visibility = c8.radio("Visibility", list(VISIBILITY), horizontal=True)
    c9, c10 = st.columns(2)
    rain = c9.radio("Rain", list(RAIN), horizontal=True)
    snow = c10.radio("Snow", list(SNOW), horizontal=True)

    go = st.form_submit_button("Estimate demand", type="primary")

if go:
    base = dict(date=date, temperature=temp, humidity=humidity, wind_speed=wind, sky=sky,
                visibility=visibility, rain=rain, snow=snow, holiday=holiday)
    pred = predict_bikes(model, make_row(lookup, hour=hour, **base))
    level = ("Low" if pred < q["0.25"] else "Moderate" if pred < q["0.5"]
             else "Busy" if pred < q["0.75"] else "Very busy")
    low, high = max(0, round(pred - mae)), round(pred + mae)
    st.markdown(
        f'<div class="result"><div class="sub">{date:%A, %d %B %Y} at {hour_label(hour)}</div>'
        f'<div class="big">{pred:,} bikes</div>'
        f'<div class="sub">Demand level: <b>{level}</b> · likely range {low:,} to {high:,}</div>'
        f'</div>', unsafe_allow_html=True)

    day = pd.Series({hour_label(h): predict_bikes(model, make_row(lookup, hour=h, **base))
                     for h in range(24)})
    peak = day.idxmax()
    st.write(f"Under these conditions the busiest hour of the day is **{peak}** "
             f"(about {day.max():,} bikes). The quietest is **{day.idxmin()}** "
             f"(about {day.min():,}).")
    st.subheader("The whole day")
    st.bar_chart(pd.DataFrame({"Bikes": day.values}, index=pd.Index(
        [f"{h:02d}:00" for h in range(24)], name="Hour")), color="#14b8a6")
    st.caption("An estimate based on one year of Seoul rental data, not a guarantee.")
