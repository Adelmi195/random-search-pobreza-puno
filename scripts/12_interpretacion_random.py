# %% [markdown]
# # 12 · Interpretación de Random Search: ¿qué hiperparámetros importan y dónde está la región buena?
# Se combinan los **154 sorteos independientes** disponibles (54 del script 06 + 100 del script 08; ambos evaluados con
# la misma CV de la semilla 2024) para estudiar el "paisaje" de la búsqueda:
# 1. Región de las configuraciones buenas (10 % superior) frente al resto.
# 2. Importancia de cada hiperparámetro: correlación de Spearman y un modelo sustituto (bosque aleatorio) que
#    predice el CV-AUC a partir de los hiperparámetros.
# 3. Por qué el sorteo explora mejor que una malla: proyección sobre un único hiperparámetro.

# %%
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIG, SEED, TAB

sns.set_theme(style="whitegrid")
HP = ["learning_rate", "max_iter", "max_leaf_nodes", "max_depth", "min_samples_leaf", "l2_regularization", "max_features"]

t54 = pd.read_csv(TAB / "trials_random.csv")[["cv_auc"] + HP + ["class_weight"]].assign(origen="script 06 (54)")
t100 = pd.read_csv(TAB / "random_100_ensayos.csv")
t100 = pd.concat([t100[["cv_auc"]], pd.DataFrame([json.loads(p) for p in t100["params"]])], axis=1)[["cv_auc"] + HP + ["class_weight"]]
t100 = t100.assign(origen="script 08 (100)")
T = pd.concat([t54, t100], ignore_index=True)
T["class_weight"] = T["class_weight"].fillna("none")
T["balanced"] = (T["class_weight"] == "balanced").astype(int)
umbral = T["cv_auc"].quantile(0.90)
T["top10"] = T["cv_auc"] >= umbral
print(f"{len(T)} sorteos | umbral del 10 % superior: CV-AUC ≥ {umbral:.4f} ({T.top10.sum()} configuraciones)")

# %% 1. Región buena vs resto
rows = []
for h in HP:
    rows.append({"hiperparametro": h, "mediana_top10": T.loc[T.top10, h].median(),
                 "p25_top10": T.loc[T.top10, h].quantile(.25), "p75_top10": T.loc[T.top10, h].quantile(.75),
                 "mediana_resto": T.loc[~T.top10, h].median(),
                 "rango_muestreado": f"{T[h].min():.3g} – {T[h].max():.3g}"})
reg = pd.DataFrame(rows)
reg.loc[len(reg)] = {"hiperparametro": "class_weight='balanced' (proporción)", "mediana_top10": T.loc[T.top10, "balanced"].mean(),
                     "mediana_resto": T.loc[~T.top10, "balanced"].mean()}
reg.round(4).to_csv(TAB / "random_region_buena.csv", index=False)
print(reg.round(3).to_string(index=False))

# %% 2. Importancia de los hiperparámetros
sp = {h: spearmanr(T[h], T["cv_auc"])[0] for h in HP + ["balanced"]}
Xh = T[HP + ["balanced"]].copy(); Xh["learning_rate"] = np.log10(Xh["learning_rate"]); Xh["l2_regularization"] = np.log10(Xh["l2_regularization"])
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, oob_score=True, random_state=SEED).fit(Xh, T["cv_auc"])
pi = permutation_importance(rf, Xh, T["cv_auc"], n_repeats=30, random_state=SEED)
imp = pd.DataFrame({"spearman_con_cv_auc": pd.Series(sp), "importancia_rf": pd.Series(pi.importances_mean, index=Xh.columns)})
imp = imp.sort_values("importancia_rf", ascending=False).round(4)
imp.to_csv(TAB / "random_importancia_hiperparametros.csv")
print(f"\nModelo sustituto: R² fuera de bolsa = {rf.oob_score_:.3f}")
print(imp.to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].barh(imp.index[::-1], imp["importancia_rf"][::-1], color="#3f6c9a"); ax[0].set_xlabel("Importancia por permutación (modelo sustituto)")
ax[0].set_title(f"Qué hiperparámetros explican el CV-AUC (R² OOB = {rf.oob_score_:.2f})")
ax[1].barh(imp.index[::-1], imp["spearman_con_cv_auc"][::-1], color=["#b5472f" if v < 0 else "#6b8f4e" for v in imp["spearman_con_cv_auc"][::-1]])
ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlabel("Correlación de Spearman con CV-AUC"); ax[1].set_title("Dirección del efecto")
plt.tight_layout(); plt.savefig(FIG / "random_02_importancia_hiperparametros.png", dpi=160); plt.close()

# %% 3. Paisaje: dónde están las configuraciones buenas
top4 = list(imp.index[:4])
top4 = [h for h in top4 if h != "balanced"][:4]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
for a, h in zip(ax, top4):
    a.scatter(T.loc[~T.top10, h], T.loc[~T.top10, "cv_auc"], s=18, c="#9aa7b4", alpha=.7, label="resto")
    a.scatter(T.loc[T.top10, h], T.loc[T.top10, "cv_auc"], s=30, c="#b5472f", label="10 % mejor")
    if h in ("learning_rate", "l2_regularization"): a.set_xscale("log")
    a.set_xlabel(h); a.set_ylabel("CV-AUC")
ax[0].legend(fontsize=8); plt.suptitle("Paisaje de los 154 sorteos de Random Search")
plt.tight_layout(); plt.savefig(FIG / "random_03_paisaje.png", dpi=160); plt.close()

# %% 4. Sorteo vs malla: proyección sobre un solo hiperparámetro
g = pd.read_csv(TAB / "trials_grid.csv")
r54 = pd.read_csv(TAB / "trials_random.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, h in zip(ax, ["learning_rate", "min_samples_leaf"]):
    a.scatter(g[h], g["cv_auc"], s=26, c="#6b8f4e", alpha=.8, label=f"Grid ({g[h].nunique()} valores distintos)")
    a.scatter(r54[h], r54["cv_auc"], s=26, c="#3f6c9a", alpha=.8, label=f"Random ({r54[h].nunique()} valores distintos)")
    if h == "learning_rate": a.set_xscale("log")
    a.set_xlabel(h); a.legend(fontsize=8)
ax[0].set_ylabel("CV-AUC")
plt.suptitle("Con el mismo presupuesto (54), Random Search prueba muchos más valores de cada hiperparámetro")
plt.tight_layout(); plt.savefig(FIG / "random_04_sorteo_vs_malla.png", dpi=160); plt.close()

# %% 5. Convergencia y distribución de ensayos: Random vs Grid (54 evaluaciones)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for nom, d, c in [("Grid", g, "#6b8f4e"), ("Random", r54, "#3f6c9a")]:
    ax[0].plot(d["trial"], d["best_so_far"], lw=2, color=c, label=nom); ax[0].scatter(d["trial"], d["cv_auc"], s=10, color=c, alpha=.35)
ax[0].axhline(0.7057, color="k", ls="--", lw=1); ax[0].set_xlabel("Evaluación n.º"); ax[0].set_ylabel("CV-AUC (línea: mejor acumulado)")
ax[0].set_title("Convergencia con 54 evaluaciones"); ax[0].legend()
d2 = pd.concat([g.assign(m="Grid"), r54.assign(m="Random")])
sns.violinplot(data=d2, x="m", y="cv_auc", hue="m", palette=["#6b8f4e", "#3f6c9a"], inner="quartile", ax=ax[1], legend=False)
ax[1].axhline(0.7057, color="k", ls="--", lw=1); ax[1].text(1.45, 0.708, "HGB por defecto", ha="right", fontsize=8)
ax[1].set_xlabel(""); ax[1].set_ylabel(""); ax[1].set_title("CV-AUC de las 54 configuraciones evaluadas")
plt.tight_layout(); plt.savefig(FIG / "random_05_random_vs_grid.png", dpi=160); plt.close()
print("\nFiguras guardadas.")
