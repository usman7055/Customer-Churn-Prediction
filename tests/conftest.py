"""Shared pytest fixtures.

The fixtures use the real working dataset. For fast training/prediction tests a
stratified 700-row subset of the real data is written to a temporary Excel file
and the full training pipeline is run on it inside a temporary directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_PATH  # noqa: E402
from src.preprocessing import clean_data, load_data  # noqa: E402
from src.train import run_training  # noqa: E402


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """Raw dataset exactly as loaded from the working Excel file."""
    return load_data(DATA_PATH)


@pytest.fixture(scope="session")
def clean_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Cleaned dataset."""
    return clean_data(raw_df)


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory, clean_df: pd.DataFrame) -> dict:
    """Train all three models on a 700-row stratified subset into a temp folder."""
    subset, _ = train_test_split(
        clean_df, train_size=700, random_state=7, stratify=clean_df["Churn Value"]
    )
    subset = subset.sort_index().reset_index(drop=True)

    temp_root = tmp_path_factory.mktemp("churn_training")
    data_file = temp_root / "small_telco.xlsx"
    subset.to_excel(data_file, index=False, sheet_name="Telco_Churn")

    models_dir = temp_root / "models"
    metadata = run_training(
        data_path=data_file,
        models_dir=models_dir,
        save_figures=False,
        verbose=False,
    )
    return {
        "models_dir": models_dir,
        "metadata": metadata,
        "data_file": data_file,
        "rows": len(subset),
        "test_rows": len(subset) - int(round(len(subset) * 0.8)),
    }
