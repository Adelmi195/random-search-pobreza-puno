# %% [markdown]
# # 05 · Línea base y protocolo de validación
# **Protocolo (idéntico para todos los métodos):**
# 1. El conjunto *test* (≈20 %, 225 hogares) NO se toca hasta el script 08.
# 2. Toda selección de modelo usa CV de 5 pliegues, estratificada y agrupada por conglomerado,
#    sobre el conjunto *train* (898 hogares).
# 3. Métrica principal de optimización: ROC-AUC. Se reportan también AP (área bajo curva PR),
#    F1 y exactitud balanceada con umbral 0.5.
#
# Modelos de referencia: clasificador de prevalencia (Dummy), regresión logística y
# `HistGradientBoostingClassifier` con hiperparámetros por defecto.

# %%
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TAB, feature_lists, load_model_data, make_cv, make_preprocessor, split_xy

df = load_model_data()
num, cat = feature_lists(df)
Xtr, ytr, gtr, Xte, yte = split_xy(df, num, cat)
print(f"train={len(Xtr)}  test={len(Xte)}  | numéricas={len(num)}  categóricas={len(cat)}")

# %%
modelos = {
    "Dummy (prevalencia)": Pipeline([("prep", make_preprocessor(num, cat)), ("clf", DummyClassifier(strategy="prior"))]),
    "Regresión logística": Pipeline([("prep", make_preprocessor(num, cat, scale=True)),
                                     ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
    "HistGradientBoosting (defecto)": Pipeline([("prep", make_preprocessor(num, cat)),
                                                ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
}
scoring = {"roc_auc": "roc_auc", "avg_precision": "average_precision", "f1": "f1",
           "bal_accuracy": "balanced_accuracy"}

filas = []
for nombre, pipe in modelos.items():
    t0 = time.time()
    r = cross_validate(pipe, Xtr, ytr, groups=gtr, cv=make_cv(SEED), scoring=scoring)
    fila = {"modelo": nombre, "tiempo_s": round(time.time() - t0, 2)}
    for m in scoring:
        fila[f"{m}_media"] = r[f"test_{m}"].mean()
        fila[f"{m}_sd"] = r[f"test_{m}"].std()
    filas.append(fila)
base = pd.DataFrame(filas).round(4)
base.to_csv(TAB / "baseline_cv.csv", index=False)
print(base.to_string(index=False))
