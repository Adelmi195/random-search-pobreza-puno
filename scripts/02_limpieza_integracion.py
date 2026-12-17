# %% [markdown]
# # 02 · Limpieza e integración
# * Une Módulo 01 (vivienda) y Sumaria (variable `POBREZA`) por la llave del hogar
#   (`CONGLOME`, `VIVIENDA`, `HOGAR`).
# * Conserva solo hogares con entrevista completa (los registros con campos en blanco son
#   viviendas sin información de vivienda: ausentes, rechazos, desocupadas).
# * Convierte códigos de "no sabe / no responde" a valores perdidos.
# * Define la variable objetivo `pobre` (1 = pobre extremo o no extremo; 0 = no pobre).

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA_INTERIM, DATA_RAW

KEY = ["CONGLOME", "VIVIENDA", "HOGAR"]

viv = pd.read_csv(DATA_RAW / "enaho2024_modulo01_puno.csv", dtype=str)
sum_ = pd.read_csv(DATA_RAW / "enaho2024_modulo34_sumaria_puno.csv", dtype=str)
for d in (viv, sum_):
    for c in d.columns:
        d[c] = d[c].str.strip().replace({"": np.nan})
print("Módulo 01:", viv.shape, "| Sumaria:", sum_.shape)

# %% [markdown]
# ## Validaciones de calidad antes de unir

# %%
assert not viv.duplicated(KEY).any(), "Llaves duplicadas en Módulo 01"
assert not sum_.duplicated(KEY).any(), "Llaves duplicadas en Sumaria"

viv_ok = viv[viv["P101"].notna()].copy()          # P101 (tipo de vivienda) vacío = sin entrevista de vivienda
print(f"Hogares con módulo de vivienda completo: {len(viv_ok):,} de {len(viv):,}")

cols_viv = KEY + [
    "UBIGEO", "ESTRATO", "ALTITUD",
    "P101", "P102", "P103", "P103A", "P104", "P104A", "P105A", "P106A",
    "P110", "P111A", "P1121", "P113A",
    "P1141", "P1142", "P1143", "P1144",
]
cols_sum = KEY + ["MIEPERHO", "PERCEPHO", "POBREZA", "FACTOR07"]

df = viv_ok[cols_viv].merge(sum_[cols_sum], on=KEY, how="inner", validate="one_to_one")
print("Hogares tras el cruce:", len(df))
assert len(df) == len(sum_) == len(viv_ok), "El cruce debería ser 1 a 1"

# %% [markdown]
# ## Tipificación y valores perdidos

# %%
numericas = ["ALTITUD", "P104", "P104A", "MIEPERHO", "PERCEPHO", "FACTOR07", "ESTRATO"]
for c in numericas:
    df[c] = pd.to_numeric(df[c], errors="coerce")
for c in ["P104", "P104A"]:
    df.loc[df[c] == 99, c] = np.nan       # 99 = missing value (diccionario INEI)
df["P105A"] = df["P105A"].replace({"9": np.nan})   # 9 = missing value

# P106A (título de propiedad) solo se pregunta a hogares con vivienda propia: NaN estructural
print("\nValores perdidos por variable (%):")
print((df.isna().mean() * 100).round(1).sort_values(ascending=False).head(8).to_string())

# %% [markdown]
# ## Variable objetivo

# %%
df["POBREZA"] = df["POBREZA"].astype(int)
df["pobre"] = df["POBREZA"].isin([1, 2]).astype(int)
print("\nPOBREZA (1=extrema, 2=no extrema, 3=no pobre):")
print(df["POBREZA"].value_counts().sort_index().to_string())
print(f"Tasa de pobreza muestral en Puno: {df['pobre'].mean():.1%}")

df.to_csv(DATA_INTERIM / "hogares_puno_integrado.csv", index=False)
print("\nGuardado:", DATA_INTERIM / "hogares_puno_integrado.csv", df.shape)
