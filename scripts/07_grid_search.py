# %% [markdown]
# # 07 · Grid Search (comparador clásico de Random Search)
# Mismo modelo, misma CV, misma métrica y **mismo número de evaluaciones (54)**.
# La malla tiene 3×3×3×2 = 54 puntos en 4 hiperparámetros; los otros 4 quedan fijos. Una malla de 3 niveles en los
# 8 hiperparámetros requeriría 3^8 = 6 561 evaluaciones: por eso la malla debe elegirse *a priori* y recortarse.

# %%
import sys
import time
import warnings
from pathlib import Path

from sklearn.model_selection import GridSearchCV

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TAB, feature_lists, load_model_data, make_cv, make_pipeline, split_xy
from src.search_space import GRID, GRID_FIJOS
from src.search_utils import registrar_resumen, trials_desde_cv_results

df = load_model_data()
num, cat = feature_lists(df)
Xtr, ytr, gtr, _, _ = split_xy(df, num, cat)

# %%
pipe = make_pipeline(num, cat, **{k.replace("clf__", ""): v for k, v in GRID_FIJOS.items()})
gs = GridSearchCV(pipe, GRID, scoring="roc_auc", cv=make_cv(SEED), n_jobs=1, refit=False)
t0 = time.time()
gs.fit(Xtr, ytr, groups=gtr)
seg = time.time() - t0

trials = trials_desde_cv_results(gs.cv_results_, seg)
for k, v in GRID_FIJOS.items():                       # completar columnas fijas para poder comparar
    trials[k.replace("clf__", "")] = v
trials.to_csv(TAB / "trials_grid.csv", index=False)
registrar_resumen("Grid Search", gs.best_params_ | GRID_FIJOS, gs.best_score_, len(trials), seg)

print(f"Grid Search | {len(trials)} combinaciones | {seg:.0f} s | mejor CV-AUC = {gs.best_score_:.4f}")
print("Mejor combinación:", {k.replace('clf__', ''): v for k, v in gs.best_params_.items()})
print(f"Ensayos del grid que superan al HGB por defecto (0.7057): {(trials['cv_auc'] > 0.7057).mean():.0%}")
