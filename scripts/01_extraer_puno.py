# %% [markdown]
# # 01 · Extracción de los hogares de Puno (ENAHO 2024)
# Lee los CSV completos del INEI (nacionales) y conserva solo el departamento de Puno
# (UBIGEO que empieza con "21"). Genera los archivos de `data/raw/` (NO se versionan por licencia; ver NOTICE_DATOS.md).
#
# Fuente: INEI, Encuesta Nacional de Hogares 2024 — https://proyectos.inei.gob.pe/microdatos/
#   * Módulo 01 (Características de la vivienda y del hogar): Enaho01-2024-100.csv
#   * Módulo 34 (Sumaria, variables calculadas): Sumaria-2024.csv

# %%
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA_ORIG, DATA_RAW

ARCHIVOS = {
    "enaho2024_modulo01_puno.csv": DATA_ORIG / "Enaho01-2024-100.csv",
    "enaho2024_modulo34_sumaria_puno.csv": DATA_ORIG / "Sumaria-2024.csv",
}

# %%
for salida, entrada in ARCHIVOS.items():
    if not entrada.exists():
        raise FileNotFoundError(
            f"Falta {entrada.name}. Descárguelo del INEI y colóquelo en data/inei_original/ (ver README). "
            "Si solo desea reproducir el modelado, omita los scripts 01-03: data/processed/dataset_modelado.csv ya está incluido."
        )
    df = pd.read_csv(entrada, encoding="latin-1", dtype=str, low_memory=False)
    df = df.rename(columns={"AÑO": "ANIO"})
    df["UBIGEO"] = df["UBIGEO"].str.strip().str.zfill(6)
    puno = df[df["UBIGEO"].str.startswith("21")].copy()
    puno.to_csv(DATA_RAW / salida, index=False, encoding="utf-8")
    print(f"{entrada.name}: {len(df):,} filas nacionales -> {len(puno):,} filas de Puno ({salida})")
