import pandas as pd


def add_features(
    X: pd.DataFrame,
    obese: bool = True,
    smoker_obese: bool = True,
    age_sq: bool = True,
) -> pd.DataFrame:
    """Add engineered features. Flags let us switch each one on/off for ablation."""
    X = X.copy()
    is_obese = (X["bmi"] >= 30).astype(int)
    is_smoker = (X["smoker"] == "yes").astype(int)

    if obese:
        X["obese"] = is_obese
    if smoker_obese:
        X["smoker_obese"] = is_smoker * is_obese
    if age_sq:
        X["age_sq"] = X["age"] ** 2
    return X