from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LinearRegression

from src.data import build_preprocessor
from src.features import add_features


def build_model(estimator=None, **feature_flags) -> Pipeline:
    """Full pipeline: engineered features -> encoding -> estimator."""
    if estimator is None:
        estimator = LinearRegression()
    return Pipeline([
        ("features", FunctionTransformer(add_features, kw_args=feature_flags)),
        ("prep", build_preprocessor()),
        ("model", estimator),
    ])