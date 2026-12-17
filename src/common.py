"""Utilidades compartidas: rutas, semilla, validación cruzada y preprocesamiento."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_ORIG = ROOT / "data" / "inei_original"
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
for _p in (DATA_RAW, DATA_INTERIM, DATA_PROC, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 2024          # semilla global del proyecto
N_SPLITS = 5         # pliegues de la validación cruzada
BUDGET = 54          # nº de configuraciones evaluadas por método (presupuesto común)
TARGET = "pobre"
GROUP = "CONGLOME"   # unidad de agrupamiento (conglomerado muestral)


def load_model_data() -> pd.DataFrame:
    """Dataset final de modelado con columna `split` (train / test)."""
    return pd.read_csv(DATA_PROC / "dataset_modelado.csv", dtype={"CONGLOME": str, "UBIGEO": str})


def feature_lists(df: pd.DataFrame):
    """Devuelve (numéricas, categóricas) a partir de las columnas del dataset."""
    meta = {TARGET, GROUP, "VIVIENDA", "HOGAR", "UBIGEO", "split", "POBREZA", "FACTOR07"}
    cols = [c for c in df.columns if c not in meta]
    cat = [c for c in cols if df[c].dtype == object or str(df[c].dtype) in ("category", "str")]
    num = [c for c in cols if c not in cat]
    return num, cat


def make_preprocessor(num, cat, scale: bool = False) -> ColumnTransformer:
    """Imputación + one-hot. `scale=True` estandariza las numéricas (necesario para la regresión logística)."""
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat),
        ]
    )


def make_cv(seed: int = SEED) -> StratifiedGroupKFold:
    """CV estratificada por clase y agrupada por conglomerado (evita fuga entre hogares vecinos)."""
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)


def make_pipeline(num, cat, **hgb_params):
    """Pipeline = preprocesamiento + HistGradientBoostingClassifier con hiperparámetros dados."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(random_state=SEED, **hgb_params)
    return Pipeline([("prep", make_preprocessor(num, cat)), ("clf", clf)])


def split_xy(df: pd.DataFrame, num, cat):
    """Devuelve X_train, y_train, g_train, X_test, y_test."""
    tr, te = df[df.split == "train"], df[df.split == "test"]
    return tr[num + cat], tr[TARGET], tr[GROUP], te[num + cat], te[TARGET]
