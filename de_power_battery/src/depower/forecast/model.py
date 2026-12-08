"""Walk-forward gradient boosting: for each calendar month, train only on days before it."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
              l2_regularization=1.0, random_state=0)


def walk_forward(df: pd.DataFrame, feature_cols: list[str], first_test: str = "2024-01-01",
                 min_train_rows: int = 2000) -> pd.Series:
    """Return absolute price predictions (EUR/MWh) indexed like df, for all test months."""
    usable = df.dropna(subset=feature_cols + ["y"])
    out = []
    for month in pd.period_range(first_test, df["day"].max(), freq="M"):
        start, end = month.start_time, month.end_time
        train = usable[usable["day"] < start]  # strictly earlier days only
        test = df[(df["day"] >= start) & (df["day"] <= end)].dropna(subset=feature_cols)
        if len(train) < min_train_rows or test.empty:
            continue
        model = HistGradientBoostingRegressor(**PARAMS).fit(train[feature_cols], train["y"])
        out.append(pd.Series(model.predict(test[feature_cols]) + test["pd_mean"], index=test.index))
    return pd.concat(out) if out else pd.Series(dtype=float)
