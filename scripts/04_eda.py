# %% [markdown]
# # 04 · Análisis exploratorio (solo con el conjunto de entrenamiento)
# Para no contaminar la evaluación final, el EDA usa únicamente `split == "train"`,
# salvo la tasa de pobreza ponderada, que se calcula con toda la muestra a modo descriptivo.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIG, TAB, load_model_data

sns.set_theme(style="whitegrid", context="notebook")
df = load_model_data()
tr = df[df.split == "train"].copy()
print(df.shape, tr.shape)

# %% [markdown]
# ## 1. Pobreza muestral vs. ponderada (factor de expansión)

# %%
tasa_m = df["pobre"].mean()
tasa_p = np.average(df["pobre"], weights=df["FACTOR07"])
print(f"Tasa de pobreza en la muestra (sin ponderar): {tasa_m:.1%}")
print(f"Tasa de pobreza ponderada con FACTOR07      : {tasa_p:.1%}")
pd.DataFrame({"indicador": ["muestral", "ponderada"], "tasa_pobreza": [tasa_m, tasa_p]}).to_csv(
    TAB / "eda_tasa_pobreza.csv", index=False)

# %% [markdown]
# ## 2. Pobreza por provincia y por área

# %%
prov = tr.groupby("provincia")["pobre"].agg(tasa="mean", n="size").sort_values("tasa")
prov.round(3).to_csv(TAB / "eda_pobreza_por_provincia.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2, 1]})
ax[0].barh(prov.index, prov["tasa"] * 100, color="#b5472f")
for i, (t, n) in enumerate(zip(prov["tasa"], prov["n"])):
    ax[0].text(t * 100 + 0.8, i, f"{t:.0%} (n={n})", va="center", fontsize=8)
ax[0].set_xlabel("% de hogares pobres (train)"); ax[0].set_xlim(0, 80)
ax[0].set_title("Pobreza muestral por provincia de Puno")
area = tr.groupby("area_urbana")["pobre"].mean().rename({0: "Rural", 1: "Urbana"}) * 100
ax[1].bar(area.index, area.values, color=["#6b8f4e", "#3f6c9a"])
for i, v in enumerate(area.values):
    ax[1].text(i, v + 1, f"{v:.0f}%", ha="center")
ax[1].set_ylabel("% pobres"); ax[1].set_title("Urbano vs. rural"); ax[1].set_ylim(0, 60)
plt.tight_layout(); plt.savefig(FIG / "eda_01_provincia_area.png", dpi=160); plt.close()

# %% [markdown]
# ## 3. Pobreza según condiciones de la vivienda y servicios

# %%
vars_cat = ["piso", "pared", "techo", "agua", "saneamiento", "cocina"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, v in zip(axes.ravel(), vars_cat):
    t = tr.groupby(v)["pobre"].agg(["mean", "size"]).sort_values("mean")
    ax.bar(t.index, t["mean"] * 100, color="#b5472f")
    for i, (m, n) in enumerate(zip(t["mean"], t["size"])):
        ax.text(i, m * 100 + 1.5, f"n={n}", ha="center", fontsize=7)
    ax.set_title(v); ax.set_ylabel("% pobres"); ax.set_ylim(0, 85)
    ax.tick_params(axis="x", rotation=25)
plt.suptitle("Tasa de pobreza por característica de la vivienda (train)", y=1.0)
plt.tight_layout(); plt.savefig(FIG / "eda_02_vivienda_servicios.png", dpi=160); plt.close()

# %% [markdown]
# ## 4. Variables numéricas: hacinamiento, altitud y composición del hogar

# %%
nums = ["altitud_msnm", "personas_por_dormitorio", "miembros", "ratio_perceptores"]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, v in zip(axes, nums):
    sns.boxplot(data=tr, x="pobre", y=v, ax=ax, palette=["#6b8f4e", "#b5472f"], hue="pobre", legend=False)
    ax.set_xticks([0, 1], ["No pobre", "Pobre"]); ax.set_xlabel("")
plt.tight_layout(); plt.savefig(FIG / "eda_03_numericas.png", dpi=160); plt.close()

res = tr.groupby("pobre")[nums].median().T
res.columns = ["mediana_no_pobre", "mediana_pobre"]
res.round(2).to_csv(TAB / "eda_medianas_numericas.csv")
print(res.round(2))

# %% [markdown]
# ## 5. Conectividad y correlaciones

# %%
bin_vars = ["electricidad", "celular", "internet", "tv_cable", "telefono_fijo", "area_urbana", "vivienda_casa_indep"]
b = pd.DataFrame({v: tr.groupby(v)["pobre"].mean() for v in bin_vars}).T
b.columns = ["pobre_si_0", "pobre_si_1"]
b.round(3).to_csv(TAB / "eda_pobreza_binarias.csv")
print((b * 100).round(1))

corr = tr[["pobre", "altitud_msnm", "habitaciones", "dormitorios", "miembros", "perceptores", "ratio_perceptores",
           "personas_por_dormitorio", "personas_por_habitacion", "electricidad", "celular", "internet",
           "area_urbana"]].corr()
plt.figure(figsize=(8.5, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, annot_kws={"size": 7})
plt.title("Correlaciones (Pearson) — train"); plt.tight_layout()
plt.savefig(FIG / "eda_04_correlaciones.png", dpi=160); plt.close()
print("Figuras guardadas en", FIG)
