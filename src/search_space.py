"""Espacio de búsqueda para Random Search (método central) y para el Grid Search de comparación.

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

Criterio de las distribuciones: los parámetros cuyo efecto es multiplicativo (tasa de aprendizaje, penalización L2)
se muestrean en escala logarítmica, de modo que cada orden de magnitud tenga la misma probabilidad; el resto en escala
lineal. Es la ventaja práctica de Random Search: permite distribuciones continuas, no solo niveles fijos.
"""
import numpy as np
from scipy.stats import loguniform, randint, uniform

PREFIX = "clf__"

# ---- Random Search (distribuciones de scipy) -----------------------------------------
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


def limpiar(params: dict) -> dict:
    """Quita el prefijo `clf__` y convierte tipos numpy a nativos (para guardar en JSON/CSV)."""
    out = {}
    for k, v in params.items():
        k = k.replace(PREFIX, "")
        out[k] = v.item() if isinstance(v, np.generic) else v
    return out
