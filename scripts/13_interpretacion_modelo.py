# %% [markdown]
# # 13 · Interpretación del modelo ajustado con Random Search
# Modelo: HGB con los hiperparámetros ganadores de Random Search (script 06, búsqueda sobre train).
# * **Importancia por permutación** calculada en hogares *fuera de muestra* (5 pliegues agrupados
#   sobre los 1 123 hogares; el modelo se reajusta en cada pliegue con esos hiperparámetros).
# * **Dependencia parcial** de las variables más importantes.

# %%
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIG, GROUP, SEED, TAB, TARGET, feature_lists, load_model_data, make_pipeline

sns.set_theme(style="whitegrid")
df = load_model_data()
num, cat = feature_lists(df)
X, y, g = df[num + cat].copy(), df[TARGET], df[GROUP]
X[num] = X[num].astype(float)   # PDP de sklearn exige floats
params = json.loads((TAB / "best_params.json").read_text())["Random Search"]["best_params"]
print(params)

# %% Importancia por permutación (fuera de muestra)
imps = []
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 7).split(X, y, groups=g):
    m = make_pipeline(num, cat, **params).fit(X.iloc[tr], y.iloc[tr])
    r = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="roc_auc", n_repeats=20, random_state=SEED)
    imps.append(pd.Series(r.importances_mean, index=X.columns))
imp = pd.concat(imps, axis=1)
res = pd.DataFrame({"caida_auc_media": imp.mean(axis=1), "sd_entre_pliegues": imp.std(axis=1)}).sort_values(
    "caida_auc_media", ascending=False).round(4)
res.to_csv(TAB / "importancia_permutacion.csv")
print(res.head(12).to_string())

top = res.head(12)[::-1]
plt.figure(figsize=(7.5, 5))
plt.barh(top.index, top["caida_auc_media"], xerr=top["sd_entre_pliegues"], color="#b5472f", ecolor="#555")
plt.xlabel("Caída del AUC al permutar la variable"); plt.title("Importancia por permutación (fuera de muestra)")
plt.tight_layout(); plt.savefig(FIG / "interpretacion_01_importancia.png", dpi=160); plt.close()

# %% Dependencia parcial
# NOTA DE CALIBRACIÓN: el ganador de Random Search usa class_weight='balanced'. Eso mejora el ordenamiento (AUC) pero
# desplaza las probabilidades hacia arriba (p. ej. predicho 57 % vs observado 46 % con piso de tierra). Interprete la
# FORMA de las curvas y los contrastes relativos, no el nivel absoluto; para usar probabilidades, recalibre (Platt/isotónica). (modelo ajustado en todos los datos, solo para visualizar)
final = make_pipeline(num, cat, **params).fit(X, y)
feats = [f for f in res.index if f in num and X[f].nunique() > 2][:4]   # solo continuas/conteos
print("PDP numéricas:", feats)
fig, ax = plt.subplots(1, len(feats), figsize=(4 * len(feats), 3.6))
PartialDependenceDisplay.from_estimator(final, X, feats, ax=ax, kind="average", grid_resolution=25,
                                        line_kw={"color": "#b5472f", "lw": 2})
for a in ax: a.set_ylabel("P(pobre)")
plt.suptitle("Dependencia parcial — variables numéricas más importantes"); plt.tight_layout()
plt.savefig(FIG / "interpretacion_02_pdp.png", dpi=160); plt.close()

# %% Probabilidad media predicha por categoría de las categóricas más importantes (OOF simple)
cats_top = [f for f in res.index if f in cat][:3]
oof = pd.Series(index=X.index, dtype=float)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + 7).split(X, y, groups=g):
    oof.iloc[te] = make_pipeline(num, cat, **params).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
rows = [df.assign(p=oof).groupby(c).agg(p_pred=("p", "mean"), p_obs=(TARGET, "mean"), n=(TARGET, "size"))
        .assign(variable=c) for c in cats_top]
cc = pd.concat(rows).round(3); cc.to_csv(TAB / "categoricas_top_pred_vs_obs.csv"); print(cc.to_string())
