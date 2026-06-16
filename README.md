# Detección de recidiva local

Entrega final para comparar métodos de detección de **recidiva local clínicamente positiva o probable** en un corpus clínico.

El repositorio está preparado para revisar resultados ya generados de forma limpia, ordenada y reproducible. No hace falta entrenar modelos ni regenerar experimentos para consultar la entrega.

## Vista Rápida

| Elemento | Ubicación |
| --- | --- |
| Entregable principal | [`notebooks/00_resumen_final.ipynb`](notebooks/00_resumen_final.ipynb) |
| Cuadernos de apoyo | [`notebooks/`](notebooks/) |
| Ejecución KNN completa y optimizada en Google Colab | [`notebooks/05_colab_knn_full_gpu.ipynb`](notebooks/05_colab_knn_full_gpu.ipynb) |
| Scripts experimentales | [`scripts/`](scripts/) |
| Resultados locales requeridos | `reports/` |
| Corpus local requerido | `task/recidiva/` |

**Recomendación principal por F1:** semántica por queries con segmentación `field`.

Esta configuración obtiene el mejor equilibrio entre precisión y recall. Si el objetivo operativo prioriza minimizar falsos positivos, Regex con segmentación `heuristic` sigue siendo la alternativa más conservadora.

La nueva ejecución completa en GPU mejora el mejor resultado independiente de Sentence KNN: `full_gpu_indices_v2` con segmentación `block` alcanza F1 `0.230`, frente al F1 `0.204` de `balanced_reduced_indices_v2` con segmentación `field`. Esta mejora no cambia la recomendación principal.

## Índice

- [Resultado principal](#resultado-principal)
- [Qué abrir primero](#qué-abrir-primero)
- [Estructura](#estructura)
- [Ejecución](#ejecución)
- [Scripts experimentales](#scripts-experimentales)
- [Correspondencia de nombres](#correspondencia-de-nombres)
- [Privacidad y versionado](#privacidad-y-versionado)

## Resultado Principal

El cuaderno final analiza todas las ejecuciones disponibles con dos lecturas complementarias:

| Lectura | Qué muestra | Para qué sirve |
| --- | --- | --- |
| Por segmentación | Todas las combinaciones de familia, ejecución y segmentación, ordenadas por F1. | Elegir una configuración concreta. |
| Agregada | Una fila por ejecución, sumando `TP`, `FP` y `FN` de sus segmentaciones y recalculando métricas. | Comparar ejecuciones completas sin depender de una segmentación aislada. |

El positivo clínico se define como `POS` o `PROB`. La métrica principal es **F1**, que resume precisión y recall con el mismo peso. La tabla mantiene también `FP` y `FN` para que el coste de los errores siga siendo visible.

Como síntesis, las mejores configuraciones por familia son:

| Familia | Ejecución seleccionada | Segmentación | Precisión | Recall | F1 | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Regex | `indices_v2` | `heuristic` | 0.982 | 0.786 | 0.873 | 1 | 15 |
| Semántica por queries | `stratified_indices_v2` | `field` | 0.922 | 0.870 | 0.895 | 4 | 7 |
| Sentence KNN | `full_gpu_indices_v2` | `block` | 0.195 | 0.279 | 0.230 | 70 | 44 |
| Regex + Sentence KNN | `balanced_reduced_indices_v2` | `block` | 0.831 | 0.803 | 0.817 | 10 | 12 |

Nota: **Semántica por queries** no es semántica pura; corresponde a un método histórico en cascada que combina una capa Regex con similitud semántica basada en queries.

Los índices `v2` se crearon después de una revisión manual de las anotaciones, al detectar algunos casos inconsistentes o incompletos en los índices originales. Las versiones originales se conservan como referencia y las comparaciones finales utilizan `v2` para trabajar con las correcciones revisadas sin modificar el corpus de partida.

## Qué Abrir Primero

| Orden | Cuaderno | Uso recomendado |
| ---: | --- | --- |
| 1 | [`00_resumen_final.ipynb`](notebooks/00_resumen_final.ipynb) | Lectura ejecutiva, tablas comparativas, criterio F1 y recomendación. |
| 2 | [`01_analisis_exploratorio.ipynb`](notebooks/01_analisis_exploratorio.ipynb) | Contexto del corpus, etiquetas, segmentaciones y distribución del problema. |
| 3 | [`02_regex.ipynb`](notebooks/02_regex.ipynb) | Detalle del baseline Regex y sus errores. |
| 4 | [`03_semantica_historica.ipynb`](notebooks/03_semantica_historica.ipynb) | Análisis de la cascada histórica Regex + semántica por queries. |
| 5 | [`04_comparacion_detallada.ipynb`](notebooks/04_comparacion_detallada.ipynb) | Comparación amplia de ejecuciones y análisis cualitativo. |

Los cuadernos de análisis localizan automáticamente la raíz del proyecto y pueden ejecutarse desde la raíz o desde `notebooks/`. El cuaderno `05_colab_knn_full_gpu.ipynb` está preparado para Google Colab y carga el corpus privado desde un ZIP.

## Estructura

```text
notebooks/
  00_resumen_final.ipynb
  01_analisis_exploratorio.ipynb
  02_regex.ipynb
  03_semantica_historica.ipynb
  04_comparacion_detallada.ipynb
  05_colab_knn_full_gpu.ipynb

scripts/
  analisis_exploratorio_de_datos_recidiva.py
  regex_recidiva.py
  semantic_knn_recidiva.py
  regex_sentence_knn_recidiva.py
  recidiva_knn.py
  revisar_anotaciones_recidiva.py

reports/                         # local, no versionado
  eda/
    indices_originales/
    indices_v2/
  regex/
    indices_v2/
  semantic_queries/
    stratified_indices_v2/
  semantic_knn/
    fast_indices_v2/
    medium_indices_v2/
    balanced_reduced_indices_v2/
    full_gpu_indices_v2/
  regex_sentence_knn/
    medium_indices_v2/
    balanced_reduced_indices_v2/

task/                            # corpus local, no versionado
```

## Ejecución

Instalar dependencias mínimas para abrir y validar los cuadernos:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib seaborn stopwordsiso nbformat nbclient nbstripout jupyter
```

Abrir el entregable principal:

```bash
jupyter notebook notebooks/00_resumen_final.ipynb
```

Validar todos los cuadernos sin guardar outputs:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

for path in sorted(Path("notebooks").glob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(Path.cwd())}},
    ).execute()
    print("OK", path)
PY
```

Los resultados ya existen bajo `reports/`. Para revisar la entrega no se deben ejecutar scripts de entrenamiento, experimentación, revisión ni generación de resultados.

## Scripts Experimentales

Los scripts documentan el origen metodológico y permiten regeneraciones deliberadas en un entorno autorizado. No forman parte del flujo normal de revisión de la entrega.

| Script | Finalidad | Salida por defecto |
| --- | --- | --- |
| `scripts/analisis_exploratorio_de_datos_recidiva.py` | Estadísticas exploratorias del corpus. | `reports/eda/indices_originales/` |
| `scripts/regex_recidiva.py` | Predicciones y métricas Regex. | `reports/regex/indices_originales/` |
| `scripts/semantic_knn_recidiva.py` | Sentence KNN con embeddings y nested CV. | `reports/semantic_knn/run_default/` |
| `scripts/regex_sentence_knn_recidiva.py` | Cascada Regex + Sentence KNN. | `reports/regex_sentence_knn/run_default/` |
| `scripts/revisar_anotaciones_recidiva.py` | Revisión interactiva de anotaciones. | `reports/revision/` y `task/recidiva/` |

`sentence-transformers` y `torch` solo son necesarios si se ejecutan los scripts KNN. No son necesarios para consultar los cuadernos finales con los CSV ya generados.

## Correspondencia de Nombres

| Antes | Ahora |
| --- | --- |
| `notebooks/analisis_exploratorio_de_datos_recidiva.ipynb` | `notebooks/01_analisis_exploratorio.ipynb` |
| `notebooks/notebook_regex.ipynb` | `notebooks/02_regex.ipynb` |
| `notebooks/analisis_semantico.ipynb` | `notebooks/03_semantica_historica.ipynb` |
| `notebooks/comparacion_regex_semantica_regex_sentence.ipynb` | `notebooks/04_comparacion_detallada.ipynb` |
| `scripts/semantic_search_recidiva.py` | `scripts/semantic_knn_recidiva.py` |
| `scripts/regex_sentence_recidiva.py` | `scripts/regex_sentence_knn_recidiva.py` |
| `reports/analisis_exploratorio_de_datos` | `reports/eda/indices_originales` |
| `reports/analisis_exploratorio_de_datos_indices_v2` | `reports/eda/indices_v2` |
| `reports/regex_recidiva_indices_v2` | `reports/regex/indices_v2` |
| `reports/semantic_search_recidiva_stratified_cv_indices_v2` | `reports/semantic_queries/stratified_indices_v2` |
| `reports/semantic_search_recidiva_knn_fast_indices_v2` | `reports/semantic_knn/fast_indices_v2` |
| `reports/semantic_search_recidiva_knn_medium_indices_v2` | `reports/semantic_knn/medium_indices_v2` |
| `reports/semantic_search_recidiva_knn_balanced_reduced_indices_v2` | `reports/semantic_knn/balanced_reduced_indices_v2` |
| `reports/regex_sentence_recidiva_knn_medium_indices_v2` | `reports/regex_sentence_knn/medium_indices_v2` |
| `reports/regex_sentence_recidiva_knn_balanced_reduced_indices_v2` | `reports/regex_sentence_knn/balanced_reduced_indices_v2` |

Se eliminaron cuatro carpetas temporales porque eran validaciones parciales, no resultados finales:

- `reports/tmp_semantic_balanced_smoke`
- `reports/tmp_regex_sentence_balanced_smoke`

## Privacidad y Versionado

`task/`, `reports/`, `project/` y `.venv/` permanecen fuera de Git. Los CSV de predicciones contienen artefactos derivados y fragmentos de evidencia clínica, por lo que solo deben distribuirse por canales autorizados.

Los notebooks se versionan sin outputs mediante `nbstripout`:

```bash
python -m nbstripout --install
git check-attr filter -- notebooks/00_resumen_final.ipynb
```

Comprobaciones antes de publicar cambios:

```bash
git status --short
git check-ignore -v task/ reports/ project/
```
