import pandas as pd


def safe_str(x):
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    try:
        return str(x)
    except Exception:
        return ""