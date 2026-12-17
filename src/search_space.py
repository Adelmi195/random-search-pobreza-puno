"""Espacio de búsqueda ÚNICO para los cuatro métodos (Grid, Random, Optuna-TPE, Successive Halving).

Modelo: HistGradientBoostingClassifier (scikit-learn). 8 hiperparámetros:

| hiperparámetro      | rango                | escala      |
|---------------------|----------------------|-------------|
| learning_rate       | 0.01 – 0.30          | logarítmica |
| max_iter            | 50 – 300             | entera      |
| max_leaf_nodes      | 4 – 31               | entera      |
| max_depth           | 2 – 8                | entera      |
| min_samples_leaf    | 5 – 80               | entera      |
| l2_regularization   | 1e-3 – 10            | logarítmica |
| max_features        | 0.3 – 1.0            | uniforme    |
| class_weight        | None / 'balanced'    | categórica  |
"""
import numpy as np
from scipy.stats import loguniform, randint, uniform

PREFIX = "clf__"

# ---- Random Search / Halving (distribuciones de scipy) -----------------------------------------
DISTRIBUCIONES = {
    PREFIX + "learning_rate": loguniform(0.01, 0.30),
    PREFIX + "max_iter": randint(50, 301),
    PREFIX + "max_leaf_nodes": randint(4, 32),
    PREFIX + "max_depth": randint(2, 9),
    PREFIX + "min_samples_leaf": randint(5, 81),
    PREFIX + "l2_regularization": loguniform(1e-3, 10),
    PREFIX + "max_features": uniform(0.3, 0.7),
    PREFIX + "class_weight": [None, "balanced"],
}

# ---- Grid Search: 3 x 3 x 3 x 2 = 54 combinaciones (4 hiperparámetros; el resto fijo) ----------
# Un grid completo con 3 niveles en los 8 hiperparámetros requeriría 3^8 = 6 561 combinaciones.
GRID = {
    PREFIX + "learning_rate": [0.02, 0.07, 0.20],
    PREFIX + "max_leaf_nodes": [4, 8, 16],
    PREFIX + "min_samples_leaf": [10, 30, 60],
    PREFIX + "l2_regularization": [0.1, 5.0],
}
GRID_FIJOS = {PREFIX + "max_iter": 150, PREFIX + "max_depth": None,
              PREFIX + "max_features": 1.0, PREFIX + "class_weight": None}


def sugerir_optuna(trial):
    """Mismo espacio, expresado con la API de Optuna."""
    return {
        PREFIX + "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.30, log=True),
        PREFIX + "max_iter": trial.suggest_int("max_iter", 50, 300),
        PREFIX + "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 31),
        PREFIX + "max_depth": trial.suggest_int("max_depth", 2, 8),
        PREFIX + "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 80),
        PREFIX + "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
        PREFIX + "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        PREFIX + "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def limpiar(params: dict) -> dict:
    """Quita el prefijo `clf__` y convierte tipos numpy a nativos (para guardar en JSON/CSV)."""
    out = {}
    for k, v in params.items():
        k = k.replace(PREFIX, "")
        out[k] = v.item() if isinstance(v, np.generic) else v
    return out
