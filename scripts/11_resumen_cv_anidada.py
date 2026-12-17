# %% [markdown]
# # 11 · Resumen de la CV anidada: Random Search frente a sus comparadores
# AUC en el pliegue externo (hogares que ni el modelo ni la búsqueda vieron), por pliegue y en promedio.

# %%
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIG, TAB

filas = []
for f in sorted((TAB / "nested").glob("f*.json")):
    d, k = json.loads(f.read_text()), int(f.name[1])
    if f.name.endswith("referencias.json"):
        filas += [{"pliegue": k, "metodo": m, **{f"externo_{a}": b for a, b in v.items()}} for m, v in d.items()]
    else:
        filas.append({"pliegue": k, "metodo": d["metodo"], "cv_interno_auc": d["cv_interno_auc"], "tiempo_s": d["tiempo_s"],
                      "n_eval": d["n_eval"], **{c: d[c] for c in d if c.startswith("externo_")}})
res = pd.DataFrame(filas)
res.to_csv(TAB / "cv_anidada_por_pliegue.csv", index=False)

# %%
orden = ["HGB (defecto)", "Regresión logística", "Grid Search", "Random Search"]
res["rango"] = res.groupby("pliegue")["externo_auc"].rank(ascending=False)
resumen = res.groupby("metodo").agg(auc_media=("externo_auc", "mean"), auc_sd=("externo_auc", "std"),
                                    ap_media=("externo_avg_precision", "mean"), brier_media=("externo_brier", "mean"),
                                    cv_interno_media=("cv_interno_auc", "mean"), tiempo_busqueda_s=("tiempo_s", "mean"),
                                    rango_medio=("rango", "mean")).reindex(orden).round(4)
resumen.to_csv(TAB / "cv_anidada_resumen.csv")
print(resumen.to_string())

pv = res.pivot(index="pliegue", columns="metodo", values="externo_auc")[orden].round(4)
print("\nAUC externo por pliegue:\n", pv.to_string())
filas = []
for r in ["HGB (defecto)", "Regresión logística", "Grid Search"]:
    d = pv["Random Search"] - pv[r]
    filas.append({"Random Search menos": r, "dif_media": d.mean(), "dif_min": d.min(), "dif_max": d.max(),
                  "pliegues_a_favor": f"{(d > 0).sum()}/5"})
dif = pd.DataFrame(filas).round(4)
dif.to_csv(TAB / "cv_anidada_random_vs_resto.csv", index=False)
print("\n", dif.to_string(index=False))

# %%
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(8, 4.6))
sns.boxplot(data=pv, ax=ax, color="#e8c9bd", width=.5)
sns.stripplot(data=pv, ax=ax, color="#7a2e1c", size=7)
for i, m in enumerate(orden):
    ax.text(i, pv[m].max() + .004, f"{pv[m].mean():.3f}", ha="center", fontsize=9)
ax.set_ylabel("AUC en pliegue externo"); ax.set_xlabel("")
ax.set_title("CV anidada: AUC en hogares no vistos (5 pliegues externos)")
plt.tight_layout(); plt.savefig(FIG / "cv_anidada_auc.png", dpi=160); plt.close()
