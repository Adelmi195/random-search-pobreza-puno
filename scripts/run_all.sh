#!/usr/bin/env bash
# Reproduce el análisis. Ejecutar desde la raíz del repositorio con el entorno activado.
# Si NO tiene los microdatos del INEI, comience en el paso 04 (data/processed/dataset_modelado.csv ya está incluido).
# Tiempo aproximado en un portátil de un núcleo: 20-25 min (lo más largo: scripts 08 y 10).
set -euo pipefail
# --- Pasos 01-03: requieren data/inei_original/ con Enaho01-2024-100.csv y Sumaria-2024.csv (ver README) ---
if [ -f data/inei_original/Enaho01-2024-100.csv ] && [ -f data/inei_original/Sumaria-2024.csv ]; then
  python scripts/01_extraer_puno.py
  python scripts/02_limpieza_integracion.py
  python scripts/03_features.py
fi
python scripts/04_eda.py
python scripts/05_baseline.py
python scripts/06_random_search.py
python scripts/07_grid_search.py
python scripts/08_presupuesto_random.py      # reanudable: acepta --limite SEGUNDOS
python scripts/09_comparacion_test.py
python scripts/10_cv_anidada.py              # reanudable: acepta --limite SEGUNDOS
python scripts/11_resumen_cv_anidada.py
python scripts/12_interpretacion_random.py
python scripts/13_interpretacion_modelo.py
