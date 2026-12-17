# %% [markdown]
# # 03 · Ingeniería de características y partición train/test
# Criterios:
# * **Sin fuga de información:** no se usan ingreso, gasto, líneas de pobreza (`LINEA`, `LINPE`),
#   ni el estrato socioeconómico (`ESTRSOCIAL`), porque la pobreza monetaria se define comparando
#   gasto con la línea de pobreza.
# * Variables interpretables, agrupadas con base en el diccionario INEI.
# * Partición 80/20 **por conglomerado** (hogares del mismo conglomerado no se separan).

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA_INTERIM, DATA_PROC, SEED, TAB

# Todo como texto para que las comparaciones con códigos ("1", "2", ...) sean consistentes
df = pd.read_csv(DATA_INTERIM / "hogares_puno_integrado.csv", dtype=str)
for c in ["ALTITUD", "P104", "P104A", "MIEPERHO", "PERCEPHO", "FACTOR07", "ESTRATO", "POBREZA", "pobre"]:
    df[c] = pd.to_numeric(df[c])

PROVINCIAS = {"2101": "Puno", "2102": "Azángaro", "2103": "Carabaya", "2104": "Chucuito", "2105": "El Collao",
              "2106": "Huancané", "2107": "Lampa", "2108": "Melgar", "2109": "Moho",
              "2110": "San Antonio de Putina", "2111": "San Román", "2112": "Sandia", "2113": "Yunguyo"}

# %% [markdown]
# ## Recodificación (categorías agrupadas para evitar niveles casi vacíos)

# %%
f = pd.DataFrame(index=df.index)
f["CONGLOME"], f["VIVIENDA"], f["HOGAR"], f["UBIGEO"] = df["CONGLOME"], df["VIVIENDA"], df["HOGAR"], df["UBIGEO"]
f["POBREZA"], f["FACTOR07"], f["pobre"] = df["POBREZA"], df["FACTOR07"], df["pobre"]

# Geografía
f["provincia"] = df["UBIGEO"].str[:4].map(PROVINCIAS)
f["area_urbana"] = (df["ESTRATO"] <= 5).astype(int)           # ESTRATO 1-5 = ciudades y centros poblados >= 2 000 hab.
f["altitud_msnm"] = df["ALTITUD"]

# Vivienda
f["vivienda_casa_indep"] = (df["P101"] == "1").astype(int)
f["pared"] = df["P102"].map({"1": "noble", "2": "noble", "3": "adobe_tapia", "4": "adobe_tapia"}).fillna("otro")
f["piso"] = df["P103"].map({"1": "mejorado", "2": "mejorado", "3": "mejorado", "4": "madera",
                            "5": "cemento", "6": "tierra"}).fillna("otro")
f["techo"] = df["P103A"].map({"1": "concreto", "2": "madera_teja", "3": "madera_teja", "4": "calamina"}).fillna("otro")
f["habitaciones"] = df["P104"]
f["dormitorios"] = df["P104A"]
f["tenencia"] = df["P105A"].map({"1": "alquilada", "2": "propia", "3": "propia", "4": "propia"}).fillna("cedida_otra")
f["titulo_propiedad"] = df["P106A"].map({"1": "si", "2": "no"}).fillna("no_aplica")

# Servicios básicos
f["agua"] = df["P110"].map({"1": "red_dentro", "2": "red_fuera", "3": "pilon"}).fillna("sin_red")
f["saneamiento"] = df["P111A"].map({"1": "red", "2": "red", "3": "letrina_septico", "4": "letrina_septico",
                                    "5": "pozo_ciego"}).fillna("sin_servicio")
f["electricidad"] = (df["P1121"] == "1").astype(int)
f["cocina"] = df["P113A"].map({"1": "electr_gas", "2": "electr_gas", "3": "electr_gas",
                               "5": "carbon_lena", "6": "carbon_lena"}).fillna("bosta_otro")

# Conectividad
f["telefono_fijo"] = (df["P1141"] == "1").astype(int)
f["celular"] = (df["P1142"] == "1").astype(int)
f["tv_cable"] = (df["P1143"] == "1").astype(int)
f["internet"] = (df["P1144"] == "1").astype(int)

# Composición del hogar
f["miembros"] = df["MIEPERHO"]
f["perceptores"] = df["PERCEPHO"]
f["ratio_perceptores"] = (df["PERCEPHO"] / df["MIEPERHO"]).round(4)
# 0 dormitorios exclusivos = el hogar duerme en espacios compartidos: se usa 1 como mínimo (hacinamiento, no dato perdido)
f["personas_por_dormitorio"] = (df["MIEPERHO"] / df["P104A"].clip(lower=1)).round(3)
f["personas_por_habitacion"] = (df["MIEPERHO"] / df["P104"].clip(lower=1)).round(3)

# %% [markdown]
# ## Partición train / test agrupada por conglomerado

# %%
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
_, test_idx = next(sgkf.split(f, f["pobre"], groups=f["CONGLOME"]))
f["split"] = "train"
f.loc[f.index[test_idx], "split"] = "test"

print(f["split"].value_counts().to_string())
print(f.groupby("split")["pobre"].agg(["mean", "size"]).round(3).to_string())
assert set(f.loc[f.split == "train", "CONGLOME"]).isdisjoint(f.loc[f.split == "test", "CONGLOME"])
print("OK: ningún conglomerado aparece en train y test a la vez")

f.to_csv(DATA_PROC / "dataset_modelado.csv", index=False)

# %% [markdown]
# ## Diccionario de variables del modelo

# %%
dic = pd.DataFrame([
    ("pobre", "Objetivo", "1 = pobre (extremo o no extremo), 0 = no pobre", "Sumaria: POBREZA"),
    ("provincia", "Geografía", "Provincia (13 categorías)", "UBIGEO"),
    ("area_urbana", "Geografía", "1 = estrato geográfico 1-5 (≥ 2 000 hab.)", "ESTRATO"),
    ("altitud_msnm", "Geografía", "Altitud del conglomerado (m s. n. m.)", "ALTITUD"),
    ("vivienda_casa_indep", "Vivienda", "1 = casa independiente", "P101"),
    ("pared", "Vivienda", "Material de paredes: noble / adobe_tapia / otro", "P102"),
    ("piso", "Vivienda", "Material de pisos: mejorado / madera / cemento / tierra / otro", "P103"),
    ("techo", "Vivienda", "Material de techos: concreto / madera_teja / calamina / otro", "P103A"),
    ("habitaciones", "Vivienda", "N.º de habitaciones", "P104"),
    ("dormitorios", "Vivienda", "N.º de dormitorios", "P104A"),
    ("tenencia", "Vivienda", "alquilada / propia / cedida_otra", "P105A"),
    ("titulo_propiedad", "Vivienda", "si / no / no_aplica", "P106A"),
    ("agua", "Servicios", "red_dentro / red_fuera / pilon / sin_red", "P110"),
    ("saneamiento", "Servicios", "red / letrina_septico / pozo_ciego / sin_servicio", "P111A"),
    ("electricidad", "Servicios", "1 = alumbrado eléctrico", "P1121"),
    ("cocina", "Servicios", "Combustible principal: electr_gas / carbon_lena / bosta_otro", "P113A"),
    ("telefono_fijo", "Conectividad", "1 = tiene teléfono fijo", "P1141"),
    ("celular", "Conectividad", "1 = tiene celular", "P1142"),
    ("tv_cable", "Conectividad", "1 = TV por cable/satelital", "P1143"),
    ("internet", "Conectividad", "1 = internet fijo o móvil", "P1144"),
    ("miembros", "Hogar", "N.º de miembros del hogar", "Sumaria: MIEPERHO"),
    ("perceptores", "Hogar", "N.º de perceptores de ingresos", "Sumaria: PERCEPHO"),
    ("ratio_perceptores", "Hogar (derivada)", "perceptores / miembros", "PERCEPHO / MIEPERHO"),
    ("personas_por_dormitorio", "Hogar (derivada)", "miembros / dormitorios (hacinamiento)", "MIEPERHO / max(P104A, 1)"),
    ("personas_por_habitacion", "Hogar (derivada)", "miembros / habitaciones", "MIEPERHO / max(P104, 1)"),
], columns=["variable", "grupo", "descripción", "origen ENAHO"])
dic.to_csv(TAB / "diccionario_variables_modelo.csv", index=False)
print(dic.shape[0], "variables documentadas")
