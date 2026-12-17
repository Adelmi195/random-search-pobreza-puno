# %% [markdown]
# # 06 · Random Search de hiperparámetros (método central del trabajo)
# **Idea (Bergstra y Bengio, 2012):** en lugar de recorrer una malla, se sortean configuraciones de distribuciones
# definidas para cada hiperparámetro y se evalúa cada una con validación cruzada. Si solo unos pocos
# hiperparámetros importan realmente, una malla desperdicia evaluaciones repitiendo los mismos valores de los
# importantes; el sorteo prueba un valor distinto de *cada* hiperparámetro en cada evaluación.
#
# * Modelo: `HistGradientBoostingClassifier` · 8 hiperparámetros (ver `src/search_space.py`).
# * 54 configuraciones × 5 pliegues (CV estratificada y agrupada por conglomerado) · métrica: ROC-AUC.
# * Aquí se guardan **todos** los ensayos, no solo el mejor: sirven para interpretar el paisaje de la búsqueda.

# %%
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import BUDGET, SEED, TAB, feature_lists, load_model_data, make_cv, make_pipeline, split_xy
from src.search_space import DISTRIBUCIONES
from src.search_utils import registrar_resumen, trials_desde_cv_results

df = load_model_data()
num, cat = feature_lists(df)
Xtr, ytr, gtr, _, _ = split_xy(df, num, cat)

# %%
rs = RandomizedSearchCV(make_pipeline(num, cat), DISTRIBUCIONES, n_iter=BUDGET, scoring="roc_auc",
                        cv=make_cv(SEED), random_state=SEED, n_jobs=1, refit=False)
t0 = time.time()
rs.fit(Xtr, ytr, groups=gtr)
seg = time.time() - t0

trials = trials_desde_cv_results(rs.cv_results_, seg)
trials.to_csv(TAB / "trials_random.csv", index=False)
registrar_resumen("Random Search", rs.best_params_, rs.best_score_, len(trials), seg)

# %% [markdown]
# ## Resultado

# %%
print(f"Random Search | {len(trials)} configuraciones | {seg:.0f} s | mejor CV-AUC = {rs.best_score_:.4f}")
print("Mejor configuración:")
for k, v in rs.best_params_.items():
    print(f"  {k.replace('clf__', ''):<18} {v}")
print("\nResumen de los 54 ensayos (CV-AUC):")
print(trials["cv_auc"].describe().round(4).to_string())
base = pd.read_csv(TAB / "baseline_cv.csv").set_index("modelo")["roc_auc_media"]
print(f"\nHGB por defecto: {base['HistGradientBoosting (defecto)']:.4f} | "
      f"ensayos que superan al defecto: {(trials['cv_auc'] > base['HistGradientBoosting (defecto)']).mean():.0%}")
