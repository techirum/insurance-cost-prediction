import numpy as np
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data import RANDOM_STATE

CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = {"MAE": "neg_mean_absolute_error",
           "RMSE": "neg_root_mean_squared_error",
           "R2": "r2"}


def cv_evaluate(name, pipe, X, y) -> dict:
    s = cross_validate(pipe, X, y, cv=CV, scoring=SCORING)
    return {"model": name,
            "MAE": -s["test_MAE"].mean(),
            "RMSE": -s["test_RMSE"].mean(),
            "RMSE_std": s["test_RMSE"].std(),
            "R2": s["test_R2"].mean()}


def test_metrics(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}