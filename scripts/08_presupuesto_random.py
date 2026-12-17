# %% [markdown]
# # 08 · ¿Cuántos sorteos necesita Random Search? (curva de presupuesto)
# 1. Se ejecuta una búsqueda aleatoria **larga e independiente** (100 sorteos, semilla distinta a la del script 06).
# 2. Cada configuración se **re-evalúa con 2 semillas de CV nuevas** ("re-CV"): estima su desempeño sin el optimismo de
#    haber sido elegida por ser la mejor en los pliegues originales.
# 3. Se simula, con 2 000 permutaciones de los 100 sorteos, lo que habría pasado con un presupuesto de n = 1…100:
#    el mejor CV-AUC visto (lo que reporta la búsqueda) y el re-CV de la configuración elegida (lo que de verdad se gana).
# 4. Resultado teórico: si una fracción q del espacio es "buena", P(≥1 acierto en n sorteos) = 1 − (1 − q)^n.
#
# **Cautelas:** (a) la simulación remuestrea siempre los mismos 100 sorteos sin reposición, por lo que las bandas se
# estrechan artificialmente al acercarse a n = 100 (con n = 100 solo hay una elección posible): léase hasta n ≈ 50;
# (b) el re-CV usa otras particiones de pliegues, así que su nivel absoluto puede diferir algo del CV original por
# azar de partición; lo informativo es la comparación entre n y frente al modelo por defecto con las mismas semillas.
#
# Uso: python scripts/08_presupuesto_random.py [--limite SEGUNDOS]   (reanudable)

# %%
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import RandomizedSearchCV, cross_val_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIG, SEED, TAB, feature_lists, load_model_data, make_cv, make_pipeline, split_xy
from src.search_space import DISTRIBUCIONES, limpiar

LIMITE = float(sys.argv[sys.argv.index("--limite") + 1]) if "--limite" in sys.argv else float("inf")
T0 = time.time()
N = 100
RESEEDS = [101, 102]
df = load_model_data()
num, cat = feature_lists(df)
Xtr, ytr, gtr, _, _ = split_xy(df, num, cat)
F = TAB / "random_100_ensayos.csv"

# %% 1. Búsqueda larga independiente
if not F.exists():
    rs = RandomizedSearchCV(make_pipeline(num, cat), DISTRIBUCIONES, n_iter=N, scoring="roc_auc",
                            cv=make_cv(SEED), random_state=SEED + 1, n_jobs=1, refit=False)
    rs.fit(Xtr, ytr, groups=gtr)
    t = pd.DataFrame({"trial": range(1, N + 1), "cv_auc": rs.cv_results_["mean_test_score"],
                      "params": [json.dumps(limpiar(p)) for p in rs.cv_results_["params"]]})
    t["reCV_auc"] = np.nan
    t.to_csv(F, index=False)
    print(f"Búsqueda larga lista ({time.time() - T0:.0f} s)")

# %% 2. Re-evaluación con semillas nuevas (reanudable)
t = pd.read_csv(F)
for i in t.index[t["reCV_auc"].isna()]:
    if time.time() - T0 > LIMITE:
        print(f"Límite alcanzado: {t['reCV_auc'].notna().sum()}/{N} re-evaluadas. Vuelva a ejecutar."); t.to_csv(F, index=False); sys.exit(0)
    pipe = make_pipeline(num, cat, **json.loads(t.loc[i, "params"]))
    t.loc[i, "reCV_auc"] = np.mean([cross_val_score(pipe, Xtr, ytr, groups=gtr, cv=make_cv(s), scoring="roc_auc").mean()
                                    for s in RESEEDS])
t.to_csv(F, index=False)
ref_def = np.mean([cross_val_score(make_pipeline(num, cat), Xtr, ytr, groups=gtr, cv=make_cv(s), scoring="roc_auc").mean()
                   for s in RESEEDS])
print(f"Re-CV del HGB por defecto (mismas semillas): {ref_def:.4f}")

# %% 3. Simulación del efecto del presupuesto
rng = np.random.default_rng(SEED)
P = 2000
cv_, re_ = t["cv_auc"].values, t["reCV_auc"].values
perm = np.array([rng.permutation(N) for _ in range(P)])
q10 = np.quantile(re_, 0.90)                      # "buena" = 10 % superior según re-CV
filas = []
for n in range(1, N + 1):
    sub = perm[:, :n]
    pick = sub[np.arange(P), np.argmax(cv_[sub], axis=1)]
    best_cv, pick_re = cv_[pick], re_[pick]
    filas.append({"n_sorteos": n, "mejor_cv_media": best_cv.mean(), "mejor_cv_p10": np.quantile(best_cv, .1),
                  "mejor_cv_p90": np.quantile(best_cv, .9), "recv_elegida_media": pick_re.mean(),
                  "recv_elegida_p10": np.quantile(pick_re, .1), "recv_elegida_p90": np.quantile(pick_re, .9),
                  "prob_supera_defecto": (pick_re > ref_def).mean(),
                  "prob_en_top10_empirica": (pick_re >= q10).mean(), "prob_en_top10_teorica": 1 - 0.9 ** n})
curva = pd.DataFrame(filas).round(4)
curva.to_csv(TAB / "random_curva_presupuesto.csv", index=False)
print(curva[curva.n_sorteos.isin([1, 5, 10, 20, 30, 54, 75, 100])].to_string(index=False))

# %% 4. Figura
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].fill_between(curva.n_sorteos, curva.mejor_cv_p10, curva.mejor_cv_p90, color="#3f6c9a", alpha=.18)
ax[0].plot(curva.n_sorteos, curva.mejor_cv_media, color="#3f6c9a", lw=2, label="mejor CV-AUC visto (lo que reporta la búsqueda)")
ax[0].fill_between(curva.n_sorteos, curva.recv_elegida_p10, curva.recv_elegida_p90, color="#b5472f", alpha=.18)
ax[0].plot(curva.n_sorteos, curva.recv_elegida_media, color="#b5472f", lw=2, label="re-CV de la elegida (semillas de CV nuevas)")
ax[0].axhline(ref_def, color="k", ls="--", lw=1); ax[0].text(100, ref_def + .001, "HGB por defecto", ha="right", fontsize=8)
ax[0].axvline(54, color="gray", ls=":"); ax[0].text(55, ax[0].get_ylim()[0] + .002, "54 (script 06)", fontsize=8)
ax[0].set_xlabel("Número de sorteos (presupuesto)"); ax[0].set_ylabel("AUC"); ax[0].legend(fontsize=8, loc="lower right")
ax[0].set_title("Rendimientos decrecientes de Random Search")
ax[1].plot(curva.n_sorteos, curva.prob_en_top10_teorica, color="gray", ls="--", label="teoría: 1 − 0.9ⁿ")
ax[1].plot(curva.n_sorteos, curva.prob_en_top10_empirica, color="#b5472f", lw=2, label="elegida está en el 10 % mejor (re-CV)")
ax[1].plot(curva.n_sorteos, curva.prob_supera_defecto, color="#3f6c9a", lw=2, label="elegida supera al HGB por defecto")
ax[1].set_xlabel("Número de sorteos"); ax[1].set_ylabel("Probabilidad"); ax[1].legend(fontsize=8, loc="lower right")
ax[1].set_title("Probabilidad de éxito según presupuesto")
plt.tight_layout(); plt.savefig(FIG / "random_01_presupuesto.png", dpi=160); plt.close()
