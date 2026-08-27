# CV_1_Cifar_10 — Clasificación de imágenes con LBP

Proyecto de **visión por computadora clásica**: clasificar imágenes del dataset **CIFAR-10** extrayendo descriptores de textura con **LBP** (Local Binary Patterns) y entrenando con ellos un clasificador. Es un proyecto de aprendizaje; la explicación detallada de cada concepto está en [`GUIA_APRENDIZAJE.md`](GUIA_APRENDIZAJE.md).

## Estructura

```
CV_1_Cifar_10/
├── data/
│   ├── raw/          # CIFAR-10 descargado (intocable, ignorado por git)
│   └── processed/    # features LBP en .npy (regenerable, ignorado por git)
├── src/
│   ├── data.py       # cargar los batches y los nombres de clases
│   ├── features.py   # preprocesar (grises) + extraer LBP + guardar
│   ├── train.py      # entrenar el clasificador
│   ├── evaluate.py   # métricas y evaluación
│   └── __main__.py   # orquestador del pipeline
├── notebooks/        # experimentación
├── models/           # modelos entrenados (ignorado por git)
├── results/          # métricas y gráficas
├── requirements.txt
└── GUIA_APRENDIZAJE.md
```

## Instalación

```bash
pip install -r requirements.txt
```

## Datos

Descargar CIFAR-10 (versión Python) desde la página oficial y descomprimir dentro de `data/raw/`:

- https://www.cs.toronto.edu/~kriz/cifar.html

```bash
tar -xzf data/raw/cifar-10-python.tar.gz -C data/raw/
```

Debe quedar `data/raw/cifar-10-python/` con `data_batch_1..5`, `test_batch` y `batches.meta`.

## Uso

Generar las features LBP (carga los datos, extrae LBP y guarda los `.npy` en `data/processed/`):

```python
from src.features import procesado
procesado()
```

O desde la terminal, situado en la raíz del proyecto:

```bash
python -c "from src.features import procesado; procesado()"
```

Entrenar y evaluar: ver los notebooks en `notebooks/` (en desarrollo).

## Pipeline

`cargar datos → preprocesar (grises) → extraer LBP (histograma) → entrenar clasificador → evaluar`

## Estado

Fases de datos y extracción de features completadas. Entrenamiento y evaluación en desarrollo. Detalle y progreso en [`GUIA_APRENDIZAJE.md`](GUIA_APRENDIZAJE.md).
