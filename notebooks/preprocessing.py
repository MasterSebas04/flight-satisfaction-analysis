import pandas as pd

CAT_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]
DROP_COLS = [
    "id",                        # just a row number
    "Arrival Delay in Minutes",  # only column with blanks (0.04%), near-duplicate of departure delay (r = 0.84)
]
TARGET = "satisfaction"
# rating 0 = "not applicable" (didn't use it), not "worse than 1": clearly true for these 3 (see 01_eda)
NA_COLS = ["Inflight wifi service", "Ease of Online booking", "Online boarding"]

def Xy_splitting(df, TARGET=TARGET):
    """Split a dataframe into X and y, dropping the target from X."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return X, y

def prep(df, CAT_COLS=CAT_COLS, DROP_COLS=DROP_COLS, TARGET=TARGET, NA_COLS=NA_COLS):
    """Turn a raw train or test CSV into model-ready features.
    Adds a yes/no "(N/A)" column for each question in NA_COLS: 1 = the passenger rated it 0.
    """
    df = df.drop(columns=DROP_COLS)
    for col in NA_COLS:
        df[col + " (N/A)"] = (df[col] == 0).astype(int)
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(int)
    return pd.get_dummies(df, columns=CAT_COLS, drop_first=True, dtype=int)
