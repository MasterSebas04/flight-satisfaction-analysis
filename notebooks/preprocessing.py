import pandas as pd

CAT_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
DROP_COLS = [
    "id",                        # just a row number
    "Arrival Delay in Minutes",  # only column with blanks (0.04%), near-duplicate of departure delay (r = 0.84)
]
TARGET = "satisfaction"

def Xy_splitting(df, TARGET=TARGET):
    """Split a dataframe into X and y, dropping the target from X."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return X, y

def prep(df, CAT_COLS=CAT_COLS, DROP_COLS=DROP_COLS, TARGET=TARGET):
    """Turn a raw train or test CSV into model-ready features.

    Drops DROP_COLS, one-hot encodes CAT_COLS and turns the target (if present) into 0/1.
    """
    df = df.drop(columns=DROP_COLS)
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(int)
    return pd.get_dummies(df, columns=CAT_COLS, drop_first=True, dtype=int)
