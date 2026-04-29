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
| `scripts/analisis_exploratorio_de_datos_recidiva.py` | `task/recidiva` | `reports/analisis_exploratorio_de_datos` | Resume distribución del corpus, folds, grupos clínicos, etiquetas, menciones y rasgos léxicos. |
| `scripts/regex_recidiva.py` | `task/recidiva` | `reports/regex_recidiva` | Detecta menciones de recidiva local mediante reglas regex, contexto, negación y agregación documental. |
| `scripts/semantic_search_recidiva.py` | `task/recidiva` | `reports/semantic_search_recidiva` | Ejecuta búsqueda semántica con Sentence Transformers y exporta evidencias, predicciones y métricas. |

Ejemplos de ejecución:

```bash
python scripts/analisis_exploratorio_de_datos_recidiva.py
python scripts/regex_recidiva.py
python scripts/semantic_search_recidiva.py
```

Si se quiere usar otra ubicación para los datos o las salidas, los scripts aceptan argumentos como `--root` y `--out`.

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
