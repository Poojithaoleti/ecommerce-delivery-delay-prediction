import numpy as np


def encode_cyclical_features(df):

    df = df.copy()

    cyclical_features = {
        "purchase_month": 12,
        "purchase_dayofweek": 7,
        "purchase_hour": 24
    }

    for col, period in cyclical_features.items():

        values = df[col] - 1 if col == "purchase_month" else df[col]

        df[col + "_sin"] = np.sin(
            2 * np.pi * values / period
        )

        df[col + "_cos"] = np.cos(
            2 * np.pi * values / period
        )

    df = df.drop(columns=list(cyclical_features.keys()))

    return df
