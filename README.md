# Repositorio de Recidiva

Este repositorio contiene el código y los notebooks usados para analizar un corpus clínico de recidiva y comparar estrategias de detección de recidiva local. El flujo de trabajo combina análisis exploratorio, reglas basadas en expresiones regulares y búsqueda semántica con embeddings.

El repositorio no incluye el corpus clínico ni las salidas generadas. Esa separación es intencionada: permite versionar el trabajo reproducible sin subir datos locales, resultados pesados o artefactos que pueden regenerarse.

## Estructura del repositorio

| Ruta | Se versiona | Descripción |
| --- | --- | --- |
| `scripts/` | Sí | Código ejecutable para generar análisis, predicciones, métricas y comparativas. |
| `notebooks/` | Sí, solo `.ipynb` | Cuadernos narrativos para revisar e interpretar las salidas generadas. |
| `.gitignore` | Sí | Define qué carpetas y archivos locales no deben subirse al repositorio. |
| `.gitattributes` | Sí | Configura la limpieza de salidas de notebooks mediante `nbstripout`. |
| `.vscode/settings.json` | Sí | Configuración mínima del editor para excluir `task/` de búsquedas y watchers. |
| `task/` | No | Corpus local, anotaciones y datos de trabajo. |
| `reports/` | No | Resultados generados por los scripts: métricas, predicciones, evidencias y CSVs. |
| `project/` | No | Configuración o artefactos auxiliares locales del proyecto. |
| `.venv/` | No | Entorno virtual local con dependencias instaladas. |

## Scripts principales

Los scripts esperan por defecto que el corpus esté disponible en `task/recidiva` y escriben sus resultados en `reports/`.

| Script | Entrada por defecto | Salida por defecto | Propósito |
| --- | --- | --- | --- |
| `scripts/analisis_exploratorio_de_datos_recidiva.py` | `task/recidiva` | `reports/analisis_exploratorio_de_datos` | Resume distribución del corpus, folds, grupos clínicos, etiquetas, menciones y rasgos léxicos. Acepta `--index-suffix _v2`. |
| `scripts/regex_recidiva.py` | `task/recidiva` | `reports/regex_recidiva` | Detecta menciones de recidiva local mediante reglas regex, contexto, negación y agregación documental. Acepta `--index-suffix _v2`. |
| `scripts/semantic_search_recidiva.py` | `task/recidiva` | `reports/semantic_search_recidiva_knn` | Ejecuta semántica pura con Sentence Transformers + KNN de ejemplos reales y nested CV. |
| `scripts/regex_sentence_recidiva.py` | `task/recidiva` | `reports/regex_sentence_recidiva_knn` | Ejecuta el método combinado regex + Sentence Transformers KNN con nested CV. |
| `scripts/revisar_anotaciones_recidiva.py` | `task/recidiva` + reportes regex/semánticos | `task/recidiva/indice_recidiva_*_v2.csv` | Revisa detecciones sobre documentos sin anotación y genera índices v2 con log auditable de decisiones. |

Ejemplos de ejecución base:

```bash
python scripts/analisis_exploratorio_de_datos_recidiva.py
python scripts/regex_recidiva.py
.venv/bin/python scripts/semantic_search_recidiva.py --cv-mode stratified-10
.venv/bin/python scripts/regex_sentence_recidiva.py --cv-mode stratified-10
```

Si se quiere usar otra ubicación para los datos o las salidas, los scripts aceptan argumentos como `--root` y `--out`.
Los scripts de análisis, regex y búsqueda semántica también aceptan `--index-suffix _v2` para recalcular resultados usando los índices revisados.

## Flujo recomendado con índices v2

El flujo actual del proyecto trabaja contra índices `v2`, generados tras la revisión manual de candidatos. Si esos índices ya existen en `task/recidiva`, se puede empezar directamente en el paso 2.

### 1. Crear o regenerar índices v2

Este paso solo es necesario si se quiere repetir la revisión manual. El estado actual del proyecto asume que ya existen `indice_recidiva_{method}_v2.csv`.

```bash
python scripts/regex_recidiva.py \
  --root task/recidiva \
  --out reports/regex_recidiva_review \
  --methods block field heuristic line

python scripts/revisar_anotaciones_recidiva.py \
  --root task/recidiva \
  --regex-report reports/regex_recidiva_review \
  --semantic-report reports/<semantic_review_compatible> \
  --methods block field heuristic line
```

El revisor crea o actualiza:

- `task/recidiva/indice_recidiva_{method}_v2.csv`
- `task/recidiva/revision_recidiva_decisiones.csv`

Los `.ann` originales no se modifican; la versión revisada vive en los CSV de índice.

Nota: el revisor interactivo consume reportes de revisión con `regex_document_predictions.csv`/`regex_matches.csv` y `semantic_document_predictions.csv`/`semantic_matches.csv`. El script semántico actual está orientado a evaluación CV y exporta `semantic_cv_*`, por lo que esas salidas CV no son directamente intercambiables con el formato histórico de revisión.

### 2. Recalcular EDA y regex con índices v2

```bash
python scripts/analisis_exploratorio_de_datos_recidiva.py \
  --root task/recidiva \
  --index-suffix _v2 \
  --out reports/analisis_exploratorio_de_datos_indices_v2

python scripts/regex_recidiva.py \
  --root task/recidiva \
  --index-suffix _v2 \
  --out reports/regex_recidiva_indices_v2 \
  --methods block field heuristic line
```

### 3. Ejecutar semántica KNN y regex + sentence KNN con nested CV

```bash
.venv/bin/python scripts/semantic_search_recidiva.py \
  --root task/recidiva \
  --index-suffix _v2 \
  --out reports/semantic_search_recidiva_knn_balanced_indices_v2 \
  --methods block field heuristic line \
  --cv-mode stratified-10 \
  --cv-random-seed 13 \
  --inner-folds 3 \
  --selection-metric precision_constrained_fbeta \
  --fbeta-beta 0.5 \
  --min-clinical-precision 0.20 \
  --knn-k-values 3 5 7 \
  --knn-min-similarities 0.60 0.65 0.70 0.75 \
  --knn-positive-margins 0.05 0.10 0.15 \
  --knn-min-positive-neighbors 1 2 \
  --hard-negative-ratio 3 \
  --max-hard-negative-per-doc 2

.venv/bin/python scripts/regex_sentence_recidiva.py \
  --root task/recidiva \
  --index-suffix _v2 \
  --out reports/regex_sentence_recidiva_knn_balanced_indices_v2 \
  --methods block field heuristic line \
  --cv-mode stratified-10 \
  --cv-random-seed 13 \
  --inner-folds 3 \
  --selection-metric precision_constrained_fbeta \
  --fbeta-beta 0.5 \
  --min-clinical-precision 0.20 \
  --knn-k-values 3 5 7 \
  --knn-min-similarities 0.60 0.65 0.70 0.75 \
  --knn-positive-margins 0.05 0.10 0.15 \
  --knn-min-positive-neighbors 1 2 \
  --hard-negative-ratio 3 \
  --max-hard-negative-per-doc 2
```

Los dos modos con Sentence Transformers usan nested CV. En cada outer fold, los folds restantes se usan para seleccionar hiperparámetros; después se evalúa una sola vez en el fold externo. `stratified-10` es el modo recomendado porque el corpus tiene pocos positivos; `rolling-10` se conserva para comparar con los folds originales. La configuración balanceada usa `F0.5` con restricción de precisión, hard negatives y filtros conservadores de voto para reducir falsos positivos.

Las salidas principales del modo semántico KNN son:

- `semantic_cv_document_predictions.csv`
- `semantic_cv_fold_assignments.csv`
- `semantic_cv_metrics_by_method.csv`
- `semantic_cv_metrics_by_method_fold.csv`
- `semantic_cv_thresholds.csv`
- `semantic_run_config.csv`

El modo combinado genera los mismos equivalentes con prefijo `regex_sentence_`.

## Notebooks principales

Los notebooks leen las salidas de `reports/`, por lo que conviene regenerar los CSV antes de ejecutarlos si cambian los índices o los scripts.

| Notebook | Reportes esperados | Propósito |
| --- | --- | --- |
| `notebooks/analisis_exploratorio_de_datos_recidiva.ipynb` | `reports/analisis_exploratorio_de_datos_indices_v2` | Describe corpus, segmentación, folds, grupos, etiquetas y evidencia anotada con índices `v2`. |
| `notebooks/notebook_regex.ipynb` | `reports/regex_recidiva_indices_v2` | Analiza el rendimiento regex contra índices `v2`, incluyendo errores, folds, grupos y métrica clínica alternativa. |
| `notebooks/analisis_semantico.ipynb` | `reports/semantic_search_recidiva_stratified_cv_indices_v2`, `reports/regex_sentence_recidiva_knn_balanced_reduced_indices_v2` | Analiza la búsqueda semántica histórica con CV estratificada y la compara con regex + sentence KNN balanceado reducido. |
| `notebooks/comparacion_regex_semantica_regex_sentence.ipynb` | Reportes `regex_recidiva_indices_v2`, `semantic_search_recidiva_knn_*_indices_v2` y `regex_sentence_recidiva_knn_*_indices_v2` disponibles | Compara regex, semántica KNN y regex + sentence KNN, incluyendo ejecuciones `balanced` y `balanced_reduced` si existen. |

## Instalación orientativa

No hay un `requirements.txt` ni un `pyproject.toml` en el repositorio, por lo que las dependencias se documentan de forma orientativa a partir del código actual.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib seaborn stopwordsiso nbstripout
```

Dependencias adicionales según el uso:

- `pyspellchecker`: opcional para enriquecer algunas métricas lingüísticas del análisis exploratorio.
- `sentence-transformers` y `torch`: necesarias para `scripts/semantic_search_recidiva.py`.

Instalación semántica orientativa:

```bash
python -m pip install sentence-transformers torch
```

## Qué no se sube y por qué

El archivo `.gitignore` excluye varias rutas de trabajo local:

- `task/`: contiene el corpus, anotaciones `.ann`, textos `.txt` e índices locales. No se sube porque puede contener datos clínicos o material con restricciones de distribución. Cada persona debe disponer de su copia local autorizada.
- `reports/`: contiene salidas generadas por los scripts. No se sube porque son resultados regenerables, pueden ocupar bastante espacio y producen cambios grandes en Git aunque el código no haya cambiado.
- `project/`: se reserva para configuración o artefactos auxiliares locales. No se sube para evitar mezclar ajustes de entorno con el código reproducible.
- `.DS_Store`: es metadato automático de macOS y no aporta información al proyecto.
- `.venv/`: no está pensado para versionarse. En esta copia queda ignorado por el `.gitignore` interno del propio entorno virtual. Los entornos virtuales contienen binarios y paquetes instalados para una máquina concreta; es mejor recrearlos con `python -m venv` y `pip install`. 

En `notebooks/`, el `.gitignore` ignora todo por defecto y vuelve a permitir únicamente archivos `.ipynb`. También se excluyen los checkpoints de Jupyter (`.ipynb_checkpoints/`) porque son copias temporales generadas por el editor.

## Por qué no se suben notebooks ejecutados

Los notebooks sí se versionan porque contienen la explicación, el código de análisis y la lectura de resultados. Lo que no se quiere versionar son sus salidas ejecutadas.

La razón está en `.gitattributes`:

```gitattributes
notebooks/*.ipynb filter=nbstripout
notebooks/**/*.ipynb filter=nbstripout
```

Con el filtro `nbstripout` configurado, Git limpia las salidas de las celdas antes de guardar los notebooks en el historial. Esto elimina outputs, contadores de ejecución y resultados incrustados.

Esta política tiene varias ventajas:

- Reduce diffs enormes causados por tablas, gráficos, HTML o metadatos internos de Jupyter.
- Evita subir resultados derivados que ya se pueden reconstruir desde `reports/`.
- Reduce el riesgo de incluir rutas locales, fragmentos de datos clínicos o información sensible en outputs.
- Hace las revisiones de cambios más claras: el diff se centra en el código y la narrativa, no en artefactos de ejecución.
- Disminuye conflictos cuando varias personas ejecutan el mismo notebook en entornos distintos.

Para activar el filtro en una copia nueva del repositorio:

```bash
python -m pip install nbstripout
python -m nbstripout --install
```

Se puede comprobar la configuración con:

```bash
git check-attr filter -- notebooks/analisis_exploratorio_de_datos_recidiva.ipynb
git config --get filter.nbstripout.clean
```

## Flujo recomendado

1. Colocar el corpus autorizado en `task/recidiva`.
2. Crear y activar un entorno virtual local.
3. Instalar las dependencias necesarias.
4. Ejecutar los scripts desde la raíz del repositorio.
5. Revisar las salidas generadas en `reports/` mediante los notebooks.
6. Antes de commitear, comprobar que los notebooks están limpios y que no se han añadido datos o resultados locales.

Comprobaciones útiles:

```bash
git status --short
git check-ignore -v task/ reports/ project/ .DS_Store
```

El estado esperado del repositorio debe incluir solo código, notebooks limpios y archivos de configuración necesarios para reproducir el trabajo.
