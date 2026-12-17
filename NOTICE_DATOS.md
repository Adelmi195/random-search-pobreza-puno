# Aviso sobre los datos

## Fuente
Instituto Nacional de Estadística e Informática (INEI), *Encuesta Nacional de Hogares (ENAHO) 2024*,
Módulo 01 (Características de la vivienda y del hogar) y Módulo 34 (Sumaria).
Descarga pública: <https://proyectos.inei.gob.pe/microdatos/> (ENAHO Metodología actualizada, año 2024).
Guía oficial: <https://www.gob.pe/14307-consultar-bases-de-datos-del-inei>.

## Qué se publica en este repositorio y qué no
| Material | ¿Se incluye? | Motivo |
|---|---|---|
| Código (scripts, `src/`) | Sí, licencia MIT | Autoría propia |
| `data/processed/dataset_modelado.csv` | Sí | Dataset **derivado**: 1 123 hogares de Puno, variables recodificadas y agrupadas por la autora, sin identificadores personales |
| CSV originales del INEI y extractos crudos | **No** | No se pudo verificar una licencia que autorice su redistribución; se descargan de la fuente |
| Diccionario y ficha técnica del INEI (PDF) | **No** | Idem; se descargan junto con los módulos |

## Condiciones de uso aplicadas
* Se cita al INEI como fuente de los microdatos.
* Los resultados son del análisis de la autora y **no constituyen estadísticas oficiales** del INEI.
* No se intenta identificar a personas u hogares.

> Si el INEI confirma por escrito (o en los términos vigentes del portal) que los microdatos pueden redistribuirse,
> pueden añadirse `data/raw/*.csv` quitando esas líneas de `.gitignore`.
