# Random Search para predecir pobreza monetaria en hogares de Puno (ENAHO 2024)

Trabajo de Estadística / Machine Learning · Universidad Nacional del Altiplano Puno, FINESI.
Lenguaje: **Python 3.10+** · IDE: **Positron** · Datos reales: **ENAHO 2024 (INEI)**, Módulos 01 y 34 (Sumaria), Puno.

**Método central: Random Search** de hiperparámetros sobre un `HistGradientBoostingClassifier` (8 hiperparámetros),
comparado con Grid Search (mismo presupuesto), con el modelo por defecto y con regresión logística.

## Resultados en una mirada
CV anidada 5×5 sobre 1 123 hogares de Puno (AUC en hogares no vistos por el modelo ni por la búsqueda):

| Modelo | AUC externo |
|---|---|
| HGB por defecto | 0.685 ± 0.021 |
| Regresión logística | 0.723 ± 0.007 |
| HGB + Grid Search (54) | 0.730 ± 0.013 |
| **HGB + Random Search (54)** | **0.734 ± 0.009** |

* Random Search mejora **+0.049 AUC** al modelo por defecto (5/5 pliegues).
* Frente a Grid Search (+0.0035) y a la regresión logística (+0.010) la diferencia está **dentro del ruido**.
* **Bastan pocos sorteos:** con 5 sorteos la configuración elegida supera al modelo por defecto en >99.9 % de los casos;
  de 20 a 54 sorteos la mejora esperada es ≈ +0.001 AUC.
* La **tasa de aprendizaje** domina el rendimiento (junto con `max_iter` y `max_depth`): ensambles lentos y poco profundos.
* Variables más importantes del modelo: material del piso, hacinamiento (personas por dormitorio), internet, tamaño del
  hogar y combustible de cocina.

Informe completo: [`informe/informe.md`](informe/informe.md).

## Estructura
```
data/processed/  dataset_modelado.csv  (1 123 hogares de Puno, variables recodificadas; columna split train/test)
data/inei_original/  (vacío) aquí se colocan los CSV del INEI si desea rehacer los pasos 01-03
scripts/         01 … 13 (una etapa del proceso de ciencia de datos por script, con celdas `# %%`)
src/             utilidades: preprocesamiento, CV agrupada, espacio de búsqueda, ejecutores de búsqueda
outputs/         tablas (CSV/JSON) y figuras (PNG) generadas
informe/         informe técnico
NOTICE_DATOS.md  fuente, licencia y qué datos se publican
```

| Script | Etapa |
|---|---|
| `01_extraer_puno.py` | Extracción de Puno desde los módulos nacionales del INEI (opcional) |
| `02_limpieza_integracion.py` | Limpieza e integración de módulos (opcional) |
| `03_features.py` | Ingeniería de características y partición train/test por conglomerado (opcional) |
| `04_eda.py` | Análisis exploratorio |
| `05_baseline.py` | Línea base y protocolo de validación |
| `06_random_search.py` | **Random Search** (54 sorteos) |
| `07_grid_search.py` | Grid Search (comparador, 54 combinaciones) |
| `08_presupuesto_random.py` | ¿Cuántos sorteos hacen falta? (100 sorteos, re-CV y simulación) |
| `09_comparacion_test.py` | Comparación en test con IC bootstrap por conglomerado |
| `10_cv_anidada.py`, `11_resumen_cv_anidada.py` | Validación cruzada anidada y resumen |
| `12_interpretacion_random.py` | Importancia de hiperparámetros y región buena |
| `13_interpretacion_modelo.py` | Importancia por permutación y dependencia parcial |

## Cómo reproducir (con Positron)
1. Instale [Positron](https://positron.posit.co/) y Python 3.10 o superior. Clone el repositorio:
   `git clone https://github.com/<su-usuario>/random-search-pobreza-puno.git`
2. En Positron: **File → Open Folder…** y seleccione la carpeta del repositorio.
3. Abra una terminal (**Terminal → New Terminal**) y cree el entorno:
   ```bash
   python -m venv .venv
   source .venv/bin/activate            # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. Seleccione el intérprete `.venv` (paleta de comandos → *Interpreter: Select Interpreter Session*).
5. Ejecute los scripts **del 04 al 13, en orden**. Cada archivo tiene celdas `# %%`: en Positron puede correrlas una a
   una (`Ctrl+Enter`) o el archivo completo (botón *Run*). Todo de una vez: `bash scripts/run_all.sh`.
   El dataset procesado ya está incluido: **no hace falta descargar nada** para reproducir el modelado.
6. Para explorar los datos use el *Data Explorer* de Positron sobre `data/processed/dataset_modelado.csv`.

### Rehacer también la preparación de datos (pasos 01-03)
Los microdatos originales del INEI **no se redistribuyen** (ver `NOTICE_DATOS.md`). Descárguelos de
<https://proyectos.inei.gob.pe/microdatos/> (ENAHO Metodología actualizada, 2024; módulos 01 y 34 en CSV), copie
`Enaho01-2024-100.csv` y `Sumaria-2024.csv` en `data/inei_original/` y ejecute `bash scripts/run_all.sh`
(detecta los archivos y corre los pasos 01-03).

### Notas
* Semilla global `SEED = 2024` en `src/common.py`: resultados reproducibles con la misma versión de scikit-learn
  (desarrollado con scikit-learn 1.9). Los tiempos dependen del equipo.
* `08_presupuesto_random.py` y `10_cv_anidada.py` son **reanudables** y aceptan `--limite SEGUNDOS`.
* `outputs/tables/nested/` guarda los resultados de cada pliegue de la CV anidada; bórrelos para recalcularlos.

## Datos y licencia
Microdatos: INEI, *Encuesta Nacional de Hogares 2024*. Se publica únicamente un **dataset derivado** (variables
recodificadas, sin identificadores personales) y se cita al INEI como fuente; los resultados no son estadísticas
oficiales. Código bajo licencia MIT.

## Video de la exposición
https://youtu.be/_FRjCryGugw
