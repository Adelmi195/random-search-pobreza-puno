# %% [markdown]
# # 09 · Random Search vs. alternativas: evaluación en el conjunto de prueba (test)
# 1. **Re-validación en train** con 5 semillas de CV distintas a la usada para buscar:
#    corrige el optimismo de reportar el *máximo* de 54 configuraciones sobre los mismos pliegues.
# 2. **Evaluación en test** (225 hogares nunca vistos) de cada configuración ganadora (Random Search es el método central;
#    Grid Search, la regresión logística y el HGB por defecto son los comparadores).
# 3. **Incertidumbre:** IC 95 % por bootstrap (por conglomerado) y diferencias pareadas de AUC.

# %%
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TAB, feature_lists, load_model_data, make_cv, make_pipeline, make_preprocessor, split_xy

df = load_model_data()
num, cat = feature_lists(df)
Xtr, ytr, gtr, Xte, yte = split_xy(df, num, cat)
gte = df.loc[df.split == "test", "CONGLOME"].values
best = json.loads((TAB / "best_params.json").read_text())

modelos = {
    "Regresión logística": Pipeline([("prep", make_preprocessor(num, cat, scale=True)),
                                     ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
    "HGB (defecto)": make_pipeline(num, cat),
}
for metodo, info in best.items():
    modelos[f"HGB + {metodo}"] = make_pipeline(num, cat, **info["best_params"])
print(list(modelos))

# %% [markdown]
# ## 1. Re-validación en train con 5 semillas de CV nuevas

# %%
SEMILLAS_REVAL = [101, 102, 103, 104, 105]
reval = {}
for nombre, pipe in modelos.items():
    pts = [cross_val_score(pipe, Xtr, ytr, groups=gtr, cv=make_cv(s), scoring="roc_auc").mean() for s in SEMILLAS_REVAL]
    reval[nombre] = (np.mean(pts), np.std(pts))
    print(f"{nombre:<32} re-CV AUC = {np.mean(pts):.4f} ± {np.std(pts):.4f}")

# %% [markdown]
# ## 2. Evaluación en test

# %%
probas, filas = {}, []
for nombre, pipe in modelos.items():
    pipe.fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)[:, 1]
    probas[nombre] = p
    yhat = (p >= 0.5).astype(int)
    filas.append({
        "modelo": nombre,
        "cv_auc_busqueda": best.get(nombre.replace("HGB + ", ""), {}).get("best_cv_auc", np.nan),
        "reCV_auc_media": reval[nombre][0], "reCV_auc_sd": reval[nombre][1],
        "test_auc": roc_auc_score(yte, p), "test_avg_precision": average_precision_score(yte, p),
        "test_f1": f1_score(yte, yhat), "test_bal_accuracy": balanced_accuracy_score(yte, yhat),
        "test_brier": brier_score_loss(yte, p), "test_logloss": log_loss(yte, p),
    })
tabla = pd.DataFrame(filas).round(4)
tabla.to_csv(TAB / "comparacion_test.csv", index=False)
pd.DataFrame(probas).assign(y=yte.values, CONGLOME=gte).to_csv(TAB / "predicciones_test.csv", index=False)
print(tabla[["modelo", "cv_auc_busqueda", "reCV_auc_media", "test_auc", "test_avg_precision", "test_f1",
             "test_bal_accuracy", "test_brier"]].to_string(index=False))

# %% [markdown]
# ## 3. Bootstrap por conglomerado: IC 95 % del AUC y diferencias pareadas
# Se remuestrean conglomerados completos (con reposición) para respetar la correlación intra-conglomerado.

# %%
rng = np.random.default_rng(SEED)
y_arr = yte.values
clusters = pd.Series(np.arange(len(gte))).groupby(gte).apply(list).to_dict()
keys = list(clusters)
B = 2000
aucs = {m: [] for m in modelos}
for _ in range(B):
    idx = np.concatenate([clusters[k] for k in rng.choice(keys, size=len(keys), replace=True)])
    if y_arr[idx].min() == y_arr[idx].max():
        continue
    for m in modelos:
        aucs[m].append(roc_auc_score(y_arr[idx], probas[m][idx]))
aucs = {m: np.array(v) for m, v in aucs.items()}

ic = pd.DataFrame({m: {"auc_test": roc_auc_score(y_arr, probas[m]),
                       "ic95_inf": np.percentile(v, 2.5), "ic95_sup": np.percentile(v, 97.5)}
                   for m, v in aucs.items()}).T.round(4)
ic.to_csv(TAB / "test_auc_bootstrap_ic.csv")
print(ic.to_string())

# %%
focal = "HGB + Random Search"
filas = []
for r in [m for m in modelos if m != focal]:
    d = aucs[focal] - aucs[r]
    filas.append({"modelo": focal, "vs": r, "dif_auc_media": d.mean(), "ic95_inf": np.percentile(d, 2.5),
                  "ic95_sup": np.percentile(d, 97.5), "P(dif>0)": (d > 0).mean()})
dif = pd.DataFrame(filas).round(4)
dif.to_csv(TAB / "test_auc_diferencias_pareadas.csv", index=False)
print("\nDiferencia de AUC en test: Random Search menos cada comparador")
print(dif.to_string(index=False))
