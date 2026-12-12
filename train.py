import json
import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split

from src.model import (FEATURES, METRICS_PATH, MODEL_PATH, TARGET, build_pipeline, load_data)

SEED = 42


def scores(model, X, y):
    p = np.clip(model.predict(X), 0, None)
    return {"mae": mean_absolute_error(y, p), "rmse": mean_squared_error(y, p) ** 0.5,
            "r2": r2_score(y, p)}


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(3, shuffle=True, random_state=SEED)

    candidates = {
        "Linear Regression": (build_pipeline(LinearRegression(), scale=True), None),
        "Random Forest": (
            build_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1)),
            {"model__n_estimators": [200], "model__max_depth": [12, None],
             "model__min_samples_leaf": [1, 3]}),
        "Gradient Boosting": (
            build_pipeline(HistGradientBoostingRegressor(random_state=SEED)),
            {"model__learning_rate": [0.05, 0.1], "model__max_iter": [300, 600],
             "model__max_leaf_nodes": [15, 31]}),
    }
    results, fitted = {}, {}
    for name, (est, grid) in candidates.items():
        if grid:
            gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error",
                              n_jobs=-1).fit(X_tr, y_tr)
            best, rmse, params = gs.best_estimator_, -gs.best_score_, gs.best_params_
        else:
            best = est.fit(X_tr, y_tr)
            rmse = -cross_val_score(est, X_tr, y_tr, cv=cv,
                                    scoring="neg_root_mean_squared_error").mean()
            params = {}
        r2 = cross_val_score(best, X_tr, y_tr, cv=cv, scoring="r2").mean()
        results[name] = {"cv_rmse": rmse, "cv_r2": r2, "params": params}
        fitted[name] = best
        print(f"{name:20s} CV RMSE {rmse:7.1f}  CV R2 {r2:.4f}")

    winner = min(results, key=lambda n: results[n]["cv_rmse"])
    test, train = scores(fitted[winner], X_te, y_te), scores(fitted[winner], X_tr, y_tr)

    # Forecast-style check: train on the first 80% of the year, predict the last 20%.
    cut = int(len(df) * 0.8)
    future = scores(clone(fitted[winner]).fit(X.iloc[:cut], y.iloc[:cut]), X.iloc[cut:], y.iloc[cut:])
    print(f"Best: {winner}\nTrain {train}\nTest  {test}\nLater-in-year {future}")

    final = clone(fitted[winner]).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "best_model": winner, "comparison": results, "train": train, "test": test,
        "later_in_year": future, "rows": len(df), "mean_rentals": float(y.mean()),
        "demand_quantiles": {str(q): float(y.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)}},
        indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
