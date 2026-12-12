# Seoul Bike Demand

Predicts how many rental bikes will be taken in Seoul in a given hour from the date, hour and weather. A Streamlit page collects the inputs in plain language and returns the estimate, a demand level and the expected pattern across the day.

## Layout

```
app.py                  Streamlit app (no sidebar, one form)
train.py                Model comparison, tuning, evaluation, saves the model
src/model.py            Data loading, features, input mappings, prediction helpers
data/SeoulBikeData.csv  8,760 hourly records, Dec 2017 - Nov 2018
models/                 Saved model and metrics (created by train.py)
```

## Run

```
pip install -r requirements.txt
python train.py
streamlit run app.py
```



## Method

- Data: the 295 hours when the service was closed (always 0 rentals) are removed, leaving 8,465 hours.
- Inputs: hour, month, day of week, weekend, holiday, temperature, humidity, wind speed, visibility, solar radiation, rainfall, snowfall. Dew point and season were dropped because they duplicate temperature, humidity and month.
- The app asks for plain choices and converts them: sky condition becomes the typical solar radiation for that month and hour, visibility and rain/snow levels become typical numeric values.
- 80/20 split, 3-fold CV and GridSearchCV on RMSE to choose among Linear Regression, Random Forest and Gradient Boosting. The test set was used once.

## Results

| Model | CV RMSE | CV R² |
|---|---|---|
| Linear Regression | 448.8 | 0.517 |
| Random Forest | 176.6 | 0.925 |
| Gradient Boosting (selected) | 149.5 | 0.946 |

| Set | MAE | RMSE | R² |
|---|---|---|---|
| Train | 48.8 | 77.5 | 0.986 |
| Random 20% test | 83.4 | 159.9 | 0.935 |
| Train on first 80% of year, predict last 20% | 190.4 | 264.9 | 0.805 |

The random split mixes days from the whole year, so it is optimistic. The last row is closer to real forecasting, since the model has not seen that part of the year. Average hourly demand is about 730 bikes.

## Limitations

- Only one year of data, so seasonal patterns are learned from a single cycle.
- Typed weather is converted from plain choices (sky, visibility, rain level), so estimates are slightly less precise than with exact sensor readings.
