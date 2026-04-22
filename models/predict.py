import pandas as pd

def prepare_input(payload: dict) -> pd.DataFrame:
    return pd.DataFrame([payload])
