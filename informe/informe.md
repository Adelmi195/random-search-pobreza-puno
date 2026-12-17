# Random Search de hiperparámetros para predecir pobreza monetaria en hogares de Puno (ENAHO 2024)

**Autora:** Adelmi Cordova Apaza · FINESI, Universidad Nacional del Altiplano Puno · Estadística / Machine Learning
**Código y dataset derivado:** ver `README.md`. **Fuente de los microdatos:** INEI, ENAHO 2024 (ver `NOTICE_DATOS.md`).

## 1. Problema y objetivos
Se plantea un problema de **clasificación**: dado un hogar puneño, ¿es pobre monetario (extremo o no extremo)?
El objetivo metodológico es **aplicar Random Search** para ajustar un modelo de gradient boosting y responder tres preguntas:
1. ¿Cuánto mejora el modelo respecto a usar los hiperparámetros por defecto?
2. ¿Cómo se compara con **Grid Search** a igual presupuesto, y con una regresión logística?
3. ¿Cuántos sorteos hacen falta y qué hiperparámetros explican el rendimiento?

## 2. Datos
* **ENAHO 2024 (INEI)**, Módulo 01 (vivienda y hogar) y Módulo 34 (Sumaria), departamento de Puno (UBIGEO 21):
  1 883 registros de vivienda, de los cuales **1 123 hogares** con entrevista completa y cruce 1 a 1 con la Sumaria.
  Tasa de pobreza muestral: 34.8 % (35.0 % ponderada con `FACTOR07`).
* **Objetivo:** `pobre = 1` si `POBREZA ∈ {1, 2}`.
* **24 predictores** (15 numéricos, 9 categóricos): provincia, área urbana, altitud; materiales de pared, piso y techo,
  habitaciones, dormitorios, tenencia, título de propiedad; agua, saneamiento, electricidad, combustible de cocina;
  teléfono fijo, celular, TV por cable, internet; miembros, perceptores y razones derivadas (perceptores/miembros,
  personas por dormitorio y por habitación).
* **Sin fuga de información:** se excluyen ingreso, gasto, líneas de pobreza y estrato socioeconómico, porque la pobreza
  monetaria se define comparando gasto con la línea de pobreza.
* **Licencia:** no se verificó una licencia que autorice redistribuir los archivos del INEI; por eso el repositorio incluye
  solo el dataset derivado de modelado y el código, y los originales se descargan de la fuente.

## 3. Random Search: fundamento
Random Search (Bergstra y Bengio, 2012) sortea configuraciones de distribuciones definidas para cada hiperparámetro y
evalúa cada una con validación cruzada (CV). Frente a una malla tiene dos ventajas:
* **Dimensionalidad efectiva baja.** Si solo unos pocos hiperparámetros importan, una malla de 54 puntos con 3 niveles
  prueba apenas 3 valores distintos de cada uno, mientras que 54 sorteos prueban 54.
* **Garantía probabilística.** Si una fracción *q* del espacio es "buena", la probabilidad de acertar al menos una vez en
  *n* sorteos es 1 − (1 − *q*)ⁿ: con *q* = 5 % bastan 59 sorteos para tener 95 % de probabilidad.

## 4. Metodología
**Modelo:** `HistGradientBoostingClassifier` (scikit-learn) con 8 hiperparámetros: `learning_rate` (0.01–0.30, escala
logarítmica), `max_iter` (50–300), `max_leaf_nodes` (4–31), `max_depth` (2–8), `min_samples_leaf` (5–80),
`l2_regularization` (10⁻³–10, logarítmica), `max_features` (0.3–1.0) y `class_weight` (ninguno / balanceado).

**Validación.** Los hogares de un mismo conglomerado se parecen entre sí, por lo que toda partición es *estratificada y
agrupada por conglomerado*. Se usan: (i) partición train/test 80/20 (898/225 hogares; 146/39 conglomerados) y
(ii) **CV anidada** 5×5 sobre los 1 123 hogares (la búsqueda se repite de forma independiente dentro de cada pliegue externo).

**Comparadores (todos con 54 evaluaciones × 5 pliegues, métrica ROC-AUC):**
Random Search (8 hiperparámetros, 54 sorteos) · Grid Search (3×3×3×2 = 54 puntos en 4 hiperparámetros; los otros 4 fijos,
pues una malla de 3 niveles en los 8 serían 6 561 evaluaciones) · HGB por defecto · regresión logística.

## 5. Resultados

### 5.1 Búsqueda sobre train (CV agrupada, semilla 2024)
| Modelo | Mejor CV-AUC | Re-CV (5 semillas nuevas) | Tiempo (s)* |
|---|---|---|---|
| HGB por defecto | 0.7057 | 0.7129 ± 0.011 | — |
| Regresión logística | 0.7468 | 0.7411 ± 0.003 | — |
| Grid Search | 0.7433 | 0.7431 ± 0.007 | 35 |
| **Random Search** | **0.7513** | **0.7493 ± 0.007** | 40 |

\*Entorno de un solo núcleo. La mejor configuración de Random Search: `learning_rate` 0.015, `max_iter` 286, `max_depth` 3,
`max_leaf_nodes` 24, `min_samples_leaf` 12, `l2_regularization` 0.0035, `max_features` 0.91, `class_weight='balanced'`.

Ambos métodos generan configuraciones de **calidad media idéntica** (CV-AUC medio 0.721; 72–76 % superan al modelo por
defecto), pero Random Search tiene el doble de sorteos en la cola alta (18.5 % con AUC > 0.74 frente a 9.3 % del grid), y
es ahí donde encuentra su mejor modelo. La malla solo probó 3 tasas de aprendizaje (0.02, 0.07, 0.20), y el mejor valor de
Random Search (0.015) cae por debajo de la más baja de la malla (`outputs/figures/random_04_sorteo_vs_malla.png`).

### 5.2 ¿Cuántos sorteos hacen falta? (`outputs/figures/random_01_presupuesto.png`)
Con una búsqueda independiente de 100 sorteos, cada configuración re-evaluada con semillas de CV nuevas y 2 000
permutaciones simuladas:

| Sorteos | Re-CV esperado de la elegida | P(supera al HGB por defecto) |
|---|---|---|
| 1 | 0.735 | 87 % |
| 3 | 0.744 | 99.7 % |
| 5 | 0.746 | 99.95 % |
| 10 | 0.748 | ≈100 % |
| 20 | 0.750 | ≈100 % |
| 54 | 0.751 | ≈100 % |

(HGB por defecto con las mismas semillas: 0.717.) La mayor parte de la ganancia llega **con muy pocos sorteos**: casi
cualquier configuración regularizada supera al modelo por defecto. Entre 20 y 54 sorteos la mejora esperada es de apenas
~0.001 AUC. La probabilidad empírica de elegir una configuración del 10 % superior sigue de cerca la fórmula 1 − 0.9ⁿ.
*Cautela:* la simulación remuestrea siempre los mismos 100 sorteos, de modo que las bandas de incertidumbre se subestiman
cerca de *n* = 100.

### 5.3 Conjunto de prueba (225 hogares)
| Modelo | AUC test | IC 95 % (bootstrap por conglomerado) |
|---|---|---|
| Regresión logística | 0.632 | 0.541 – 0.714 |
| HGB por defecto | 0.664 | 0.573 – 0.746 |
| Grid Search | 0.665 | 0.576 – 0.748 |
| **Random Search** | 0.661 | 0.573 – 0.744 |

Diferencias de AUC de Random Search: +0.028 frente a la logística (IC −0.017 a 0.076), −0.003 frente al HGB por defecto
(−0.056 a 0.050) y −0.005 frente a Grid (−0.026 a 0.015). **Ninguna es significativa.** El AUC en test es muy inferior al de
CV (~0.66 vs ~0.75) para todos los modelos, incluida la logística sin ajuste (0.741 → 0.632); además el test tiene solo
39 conglomerados, por lo que su tamaño efectivo es mucho menor que 225. Esta partición es ruidosa y **no sirve para ordenar
modelos**; por eso se refuerza la comparación con CV anidada.

### 5.4 CV anidada (1 123 hogares; AUC en pliegues externos)
| Modelo | AUC (media ± sd) | AP | Brier | Rango medio |
|---|---|---|---|---|
| HGB por defecto | 0.685 ± 0.021 | 0.518 | 0.233 | 4.0 |
| Regresión logística | 0.723 ± 0.007 | 0.569 | 0.199 | 2.6 |
| Grid Search | 0.730 ± 0.013 | 0.561 | 0.195 | 2.0 |
| **Random Search** | **0.734 ± 0.009** | **0.573** | 0.201 | **1.4** |

* Random Search supera al HGB por defecto en **5 de 5 pliegues** (+0.049 AUC en promedio; rango +0.028 a +0.084).
* Frente a la regresión logística: +0.010 (4/5 pliegues; rango −0.008 a +0.030). Frente a Grid: +0.0035 (4/5; −0.012 a +0.013).
  Estas dos diferencias son **menores que la variación entre pliegues** (sd 0.009–0.013), con solo 5 pliegues no pueden
  considerarse distintas de cero.
* **Calibración:** el Brier de Random Search (0.201) es algo peor que el de Grid (0.195) y la logística (0.199) aunque su
  AUC sea mayor: el ganador usa `class_weight='balanced'`, que favorece el ordenamiento pero desplaza las probabilidades.

## 6. Interpretación

### 6.1 Qué hiperparámetros importan (154 sorteos independientes; `outputs/figures/random_02…03`)
Un bosque aleatorio sustituto que predice el CV-AUC a partir de los hiperparámetros (R² fuera de bolsa = 0.83) muestra que
**la tasa de aprendizaje domina**, seguida de `max_iter` y `max_depth`; el resto aporta poco:

| Hiperparámetro | Importancia (caída de R²) | Spearman con CV-AUC | Mediana en el 10 % mejor (vs resto) |
|---|---|---|---|
| `learning_rate` | 1.156 | −0.68 | 0.036 (vs 0.056) |
| `max_iter` | 0.256 | −0.40 | 160 (vs 183) |
| `max_depth` | 0.134 | −0.48 | 3 (vs 5) |
| `min_samples_leaf` | 0.019 | −0.17 | 25 (vs 45) |
| `l2_regularization`, `max_leaf_nodes`, `max_features`, `class_weight` | < 0.02 | −0.14 a +0.24 | sin diferencia clara |

La región buena es la de **ensambles lentos y poco profundos** (tasa < 0.06, profundidad 2–3): con solo 898 hogares, el
modelo por defecto (árboles de hasta 31 hojas y tasa 0.1) sobreajusta, y la búsqueda básicamente encuentra la regularización
adecuada. Como solo ~3 de 8 hiperparámetros importan, el caso encaja con el argumento de dimensionalidad efectiva baja.
(*Importancia calculada en muestra sobre los sorteos: úsela como orden relativo, no como magnitud exacta.*)

### 6.2 Qué predice la pobreza (modelo con los hiperparámetros de Random Search; `interpretacion_*.png`)
Importancia por permutación fuera de muestra (caída del AUC): **piso (0.034)** y **personas por dormitorio (0.032)**,
seguidos de **internet (0.020)**, tamaño del hogar (0.014), combustible de cocina (0.013) y razón de perceptores (0.010).
La provincia aporta poco una vez controladas las condiciones de la vivienda (0.003).
* **Piso:** pobreza observada de 46 % con piso de tierra, 25 % con cemento y 0 % con piso mejorado (n = 68).
* **Techo:** 14 % con concreto frente a 40 % con calamina. **Cocina:** 24 % con gas o electricidad frente a 44–50 % con
  leña, carbón, bosta u otros.
* **Hacinamiento:** el riesgo predicho sube bruscamente al pasar de ≤ 1 a ≥ 2 personas por dormitorio; **una mayor razón
  de perceptores** lo reduce.
* El tipo de abastecimiento de agua casi no discrimina (≈ 35 % de pobreza en todas las categorías).
* *Calibración:* por `class_weight='balanced'`, las probabilidades predichas están infladas (p. ej. 57 % predicho vs 46 %
  observado con piso de tierra). Se interpretan la forma y los contrastes, no el nivel; para usar probabilidades hay que recalibrar.

## 7. Limitaciones
1. Ejercicio **predictivo**, no inferencial: la ENAHO es una muestra compleja y los modelos no usan los factores de
   expansión; los resultados no son estimaciones oficiales de pobreza para Puno.
2. Muestra pequeña (1 123 hogares) y desempeño moderado (AUC ≈ 0.73): las características de la vivienda explican solo
   parte de la pobreza monetaria (no se usan ingreso ni gasto, por diseño).
3. Solo 5 pliegues externos: poca potencia para distinguir Random Search de Grid o de la regresión logística.
4. Un solo modelo (HGB) y una sola métrica de búsqueda (ROC-AUC). La malla se fijó a priori y otra malla podría rendir distinto.
5. La curva de presupuesto proviene de una única corrida de 100 sorteos; los tiempos son de un entorno de un núcleo.

## 8. Conclusiones
1. Con ~900–1 100 hogares el boosting **por defecto rinde peor que una regresión logística**; Random Search cierra y supera
   esa brecha (+0.049 AUC frente al defecto, 5/5 pliegues).
2. **Random Search es suficiente con muy pocos sorteos:** con 5 ya supera casi seguro al modelo por defecto y con ~20 se
   obtiene casi todo lo alcanzable (+0.001 adicional hasta 54).
3. A igual presupuesto, Random Search y Grid Search dan modelos **equivalentes dentro del ruido** (+0.0035 AUC); la ventaja
   de Random Search es que explora distribuciones continuas de los 8 hiperparámetros sin fijar una malla a priori y encuentra
   valores fuera de ella (tasa de aprendizaje 0.015).
4. Reportar el máximo de CV de la búsqueda no basta para comparar; se requieren CV anidada o un test grande.
5. Las condiciones de vivienda con más poder predictivo en Puno son el piso, el hacinamiento, la conectividad y la energía de cocina.

## Referencias
* INEI (2025). *Encuesta Nacional de Hogares (ENAHO) 2024: Módulos 01 y 34 (Sumaria), diccionario y ficha técnica.*
  https://proyectos.inei.gob.pe/microdatos/ · Guía: https://www.gob.pe/14307-consultar-bases-de-datos-del-inei
* Bergstra, J. y Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.
* Cawley, G. y Talbot, N. (2010). On over-fitting in model selection and subsequent selection bias in performance
  evaluation. *JMLR*, 11, 2079–2107.
* Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
