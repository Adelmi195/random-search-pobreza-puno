"""Ejecutores de Random Search y Grid Search para la CV anidada (misma configuración que los scripts 06 y 07).

Cada función recibe (X, y, grupos, numéricas, categóricas, semilla) y devuelve
(mejores_parametros_limpios, mejor_auc_cv, segundos, n_evaluaciones).
"""
import time

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from .common import BUDGET, make_cv, make_pipeline
from .search_space import DISTRIBUCIONES, GRID, GRID_FIJOS, limpiar


def run_grid(X, y, g, num, cat, seed):
    pipe = make_pipeline(num, cat, **{k.replace("clf__", ""): v for k, v in GRID_FIJOS.items()})
    gs = GridSearchCV(pipe, GRID, scoring="roc_auc", cv=make_cv(seed), n_jobs=1, refit=False)
    t0 = time.time(); gs.fit(X, y, groups=g)
    return limpiar(gs.best_params_ | GRID_FIJOS), gs.best_score_, time.time() - t0, len(gs.cv_results_["params"])


def run_random(X, y, g, num, cat, seed):
    rs = RandomizedSearchCV(make_pipeline(num, cat), DISTRIBUCIONES, n_iter=BUDGET, scoring="roc_auc",
                            cv=make_cv(seed), random_state=seed, n_jobs=1, refit=False)
    t0 = time.time(); rs.fit(X, y, groups=g)
    return limpiar(rs.best_params_), rs.best_score_, time.time() - t0, BUDGET


RUNNERS = {"Random Search": run_random, "Grid Search": run_grid}
