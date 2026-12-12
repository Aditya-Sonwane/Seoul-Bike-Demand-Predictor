from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "SeoulBikeData.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

TARGET = "rented_bike_count"
RAW_COLUMNS = ["date", TARGET, "hour", "temperature", "humidity", "wind_speed", "visibility",
               "dew_point", "solar_radiation", "rainfall", "snowfall", "seasons", "holiday",
               "functioning_day"]
# Only inputs a person can type or pick; dew point and season are redundant and dropped.
FEATURES = ["hour", "month", "day_of_week", "is_weekend", "is_holiday", "temperature",
            "humidity", "wind_speed", "visibility", "solar_radiation", "rainfall", "snowfall"]

# Plain-language choices used by the app, mapped to the numbers the model was trained on.
SKY = {"Clear": 0.8, "Partly cloudy": 0.5, "Overcast": 0.2}      # solar-radiation quantile
VISIBILITY = {"Clear": 2000, "Hazy": 900, "Foggy": 350}          # units of 10 m
RAIN = {"None": 0.0, "Light": 1.0, "Moderate": 4.0, "Heavy": 12.0}   # mm per hour
SNOW = {"None": 0.0, "Light": 1.0, "Heavy": 4.0}                 # cm per hour


def load_data(path=DATA_PATH):
    """8,760 hourly records, Dec 2017 - Nov 2018. Hours when the service was closed (always zero
    rentals) are removed, leaving 8,465 hours of normal operation."""
    df = pd.read_csv(path, encoding="latin1")
    df.columns = RAW_COLUMNS
    df = df[df["functioning_day"] == "Yes"].copy()
    d = pd.to_datetime(df["date"], dayfirst=True)
    df["month"], df["day_of_week"] = d.dt.month, d.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (df["holiday"] == "Holiday").astype(int)
    return df.reset_index(drop=True)


def build_pipeline(estimator, scale=False):
    prep = ColumnTransformer([("num", StandardScaler() if scale else "passthrough", FEATURES)])
    return Pipeline([("prep", prep), ("model", estimator)])


def solar_lookup(df):
    """Solar radiation typical for each month/hour under clear, partly cloudy and overcast skies."""
    g = df.groupby(["month", "hour"])["solar_radiation"]
    return {(m, h): {name: float(g.get_group((m, h)).quantile(q)) for name, q in SKY.items()}
            for (m, h) in g.groups}


def make_row(lookup, date, hour, temperature, humidity, wind_speed, sky, visibility, rain, snow,
             holiday):
    weekend = int(date.weekday() >= 5)
    return pd.DataFrame([{
        "hour": hour, "month": date.month, "day_of_week": date.weekday(),
        "is_weekend": weekend, "is_holiday": int(holiday), "temperature": temperature,
        "humidity": humidity, "wind_speed": wind_speed, "visibility": VISIBILITY[visibility],
        "solar_radiation": lookup[(date.month, hour)][sky],
        "rainfall": RAIN[rain], "snowfall": SNOW[snow]}])[FEATURES]


def predict_bikes(model, row):
    return max(0, int(round(float(model.predict(row)[0]))))
