# %% [markdown]
# # 10 · Validación cruzada anidada (evaluación robusta de Random Search)
# El conjunto de test de 225 hogares (39 conglomerados) es demasiado pequeño para distinguir métodos
# que difieren en centésimas de AUC. La **CV anidada** usa los 1 123 hogares:
#
# * **Lazo externo** (5 pliegues, estratificado y agrupado por conglomerado): mide el desempeño en hogares
#   que ni el modelo ni la búsqueda vieron.
# * **Lazo interno** (5 pliegues sobre el resto): Random Search y Grid Search buscan hiperparámetros con 54
#   evaluaciones cada uno *de forma independiente en cada pliegue externo*.
#
# El script es **reanudable**: guarda un JSON por (pliegue, método) en `outputs/tables/nested/` y omite lo ya hecho.
# Uso:  python scripts/10_cv_anidada.py [--limite SEGUNDOS]   (se detiene al superar el límite; vuelva a ejecutarlo)
# Duración total aproximada en un portátil de un núcleo: 8–10 min.

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import GROUP, SEED, TAB, TARGET, feature_lists, load_model_data, make_pipeline, make_preprocessor
from src.search_runners import RUNNERS

LIMITE = float(sys.argv[sys.argv.index("--limite") + 1]) if "--limite" in sys.argv else float("inf")
T_INICIO = time.time()
OUT = TAB / "nested"
OUT.mkdir(exist_ok=True)

df = load_model_data()
num, cat = feature_lists(df)
X, y, g = df[num + cat], df[TARGET], df[GROUP]

SEED_EXTERNA = SEED + 7
externo = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED_EXTERNA).split(X, y, groups=g))

def metricas(pipe, tr, te):
    pipe.fit(X.iloc[tr], y.iloc[tr])
    p = pipe.predict_proba(X.iloc[te])[:, 1]
    yt = y.iloc[te]
    return {"auc": roc_auc_score(yt, p), "avg_precision": average_precision_score(yt, p),
            "brier": brier_score_loss(yt, p), "logloss": log_loss(yt, p), "n_test": int(len(te))}

# %%
for k, (tr, te) in enumerate(externo, start=1):
    # --- referencias sin búsqueda ---
    f_base = OUT / f"f{k}_referencias.json"
    if not f_base.exists():
        logit = Pipeline([("prep", make_preprocessor(num, cat, scale=True)),
                          ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
        res = {"Regresión logística": metricas(logit, tr, te), "HGB (defecto)": metricas(make_pipeline(num, cat), tr, te)}
        f_base.write_text(json.dumps(res, indent=1))
    # --- métodos de búsqueda ---
    for nombre, run in RUNNERS.items():
        f = OUT / f"f{k}_{nombre.split()[0].lower()}.json"
        if f.exists():
            continue
        if time.time() - T_INICIO > LIMITE:
            print(f"Límite de tiempo alcanzado; vuelva a ejecutar para continuar (siguiente: pliegue {k}, {nombre}).")
            sys.exit(0)
        Xi, yi, gi = X.iloc[tr], y.iloc[tr], g.iloc[tr]
        best, cv_auc, seg, n_eval = run(Xi, yi, gi, num, cat, SEED + k)      # semilla interna distinta por pliegue
        m = metricas(make_pipeline(num, cat, **best), tr, te)
        f.write_text(json.dumps({"metodo": nombre, "pliegue": k, "best_params": best, "cv_interno_auc": cv_auc,
                                 "tiempo_s": seg, "n_eval": n_eval, **{f"externo_{a}": b for a, b in m.items()}}, indent=1))
        print(f"pliegue {k} | {nombre:<20} | CV interno {cv_auc:.4f} | AUC externo {m['auc']:.4f} | {seg:.0f}s")
print("CV anidada completa." if len(list(OUT.glob("f*_*.json"))) >= 15 else "Quedan tareas pendientes.")
