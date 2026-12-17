"""Helpers para registrar los ensayos de cada método de búsqueda."""
import json

import pandas as pd

from .common import TAB
from .search_space import limpiar

BEST_JSON = TAB / "best_params.json"


def registrar_resumen(metodo: str, best_params: dict, best_cv: float, n_eval: int,
                      tiempo_s: float, extra: dict | None = None) -> None:
    """Acumula en `best_params.json` el resultado de cada método (se puede ejecutar por partes)."""
    data = json.loads(BEST_JSON.read_text()) if BEST_JSON.exists() else {}
    data[metodo] = {"best_params": limpiar(best_params), "best_cv_auc": round(float(best_cv), 5),
                    "n_evaluaciones": int(n_eval), "tiempo_s": round(float(tiempo_s), 1), **(extra or {})}
    BEST_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def trials_desde_cv_results(cv_results: dict, tiempo_total: float) -> pd.DataFrame:
    """Convierte `cv_results_` de sklearn en una tabla de ensayos ordenada por evaluación."""
    t = pd.DataFrame(cv_results)
    out = pd.DataFrame({
        "trial": range(1, len(t) + 1),
        "cv_auc": t["mean_test_score"].values,
        "cv_auc_sd": t["std_test_score"].values,
        "fit_time_s": (t["mean_fit_time"] + t["mean_score_time"]).values * 5,
    })
    params = pd.DataFrame([limpiar(p) for p in t["params"]])
    out = pd.concat([out, params], axis=1)
    out["best_so_far"] = out["cv_auc"].cummax()
    return out
