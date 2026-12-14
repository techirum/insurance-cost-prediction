import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

TARGET = "charges"
CAT_COLS = ["sex", "smoker", "region"]
NUM_COLS = ["age", "bmi", "children"]
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV and remove duplicate rows."""
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified train/test split on smoker status."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=X["smoker"]
    )


def build_preprocessor() -> ColumnTransformer:
    """One-hot encode categoricals, pass numerics through."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")