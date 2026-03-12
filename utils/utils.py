import os
import pickle
import pandas as pd
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
MODEL_FILE = "loan_model.pkl"


def load_model(path=None):
    """Return the trained model from disk."""
    if path is None:
        path = os.path.join(MODEL_DIR, MODEL_FILE)
    with open(path, "rb") as f:
        return pickle.load(f)


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute training-style missing values in the given dataframe."""
    cat_cols = [
        "Gender",
        "Married",
        "Dependents",
        "Self_Employed",
        "Credit_History",
    ]
    for col in cat_cols:
        if col in df:
            df[col].fillna(df[col].mode()[0], inplace=True)
    num_cols = ["LoanAmount", "Loan_Amount_Term"]
    for col in num_cols:
        if col in df:
            df[col].fillna(df[col].median(), inplace=True)
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same manual label mappings used in training."""
    maps = {
        "Gender": {"Male": 1, "Female": 0},
        "Married": {"Y": 1, "N": 0},
        "Education": {"Graduate": 1, "Not Graduate": 0},
        "Self_Employed": {"Yes": 1, "No": 0},
        "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0},
    }
    for col, m in maps.items():
        if col in df:
            df[col] = df[col].map(m)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived columns used by the model."""
    if "Dependents" in df:
        df["Dependents"] = df["Dependents"].replace("3+", "3").astype(float)
    df["Total_Income"] = df.get("ApplicantIncome", 0) + df.get("CoapplicantIncome", 0)
    if "LoanAmount" in df:
        df["LoanAmount_log"] = np.log(df["LoanAmount"].replace(0, 1))
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run full pipeline of transformations on input dataframe."""
    df = fill_missing_values(df.copy())
    df = engineer_features(df)
    df = encode_categorical(df)
    return df
