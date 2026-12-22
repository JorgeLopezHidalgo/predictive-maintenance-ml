from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"

RENAMES = {
    "Air temperature": "air_temp",
    "Process temperature": "process_temp",
    "Rotational speed": "rpm",
    "Torque": "torque",
    "Tool wear": "tool_wear",
    "Machine failure": "failure",
    "Type": "type",
}

LEAKAGE = ["TWF", "HDF", "PWF", "OSF", "RNF"]
RAW = ["type", "air_temp", "process_temp", "rpm", "torque", "tool_wear"]
ENG = RAW + ["power_w", "temp_diff", "wear_torque"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the AI4I 2020 CSV and standardise column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.replace(r"\s*\[.*?\]", "", regex=True).str.strip()
    return df.rename(columns=RENAMES)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-based features without modifying the input."""
    df = df.copy()
    df["power_w"] = df["torque"] * df["rpm"] * 2 * np.pi / 60
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    df["wear_torque"] = df["tool_wear"] * df["torque"]
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split. `modes` is for evaluation only, never a model input."""
    X, y, modes = df[ENG], df["failure"], df[LEAKAGE]
    return train_test_split(
        X, y, modes, test_size=test_size, stratify=y, random_state=random_state
    )


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    """Scale numeric columns and one-hot encode `type`."""
    num = [c for c in features if c != "type"]
    return ColumnTransformer(
        [("num", StandardScaler(), num), ("cat", OneHotEncoder(), ["type"])]
    )