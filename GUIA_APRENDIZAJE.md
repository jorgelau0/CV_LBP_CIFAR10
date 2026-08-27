# Guía de aprendizaje — Proyecto CIFAR-10 + LBP

Documento vivo. Registra **qué** hemos hecho, **por qué** lo hemos hecho así, y las **explicaciones** de cada concepto. Se actualiza a medida que avanza el proyecto.

Objetivo del proyecto: construir un clasificador de imágenes de CIFAR-10 usando visión clásica — extraer descriptores de textura con **LBP** (Local Binary Patterns) y alimentar con ellos un clasificador.

---

## Mapa del pipeline

```
[✓] 1. Cargar datos              (data.py)
[✓] 2. Preprocesar / visualizar  (features.py: a_gris + notebooks)
[✓] 3. Extraer features (LBP)    (features.py: extraer_lbp, extraer_features)
[✓] 3b. Procesar y guardar todo  (features.py: procesado -> genera los .npy)
[ ] 4. Entrenar clasificador     (train.py)
[ ] 5. Evaluar                   (evaluate.py)
```

**Estado actual:** `data/processed/` ya contiene las cuatro matrices (`X_train_lbp.npy`, `X_test_lbp.npy`, `y_train.npy`, `y_test.npy`). El siguiente paso es entrenar un clasificador cargándolas con `np.load`.

---

## 1. Estructura del proyecto

### Qué hicimos
Diseñamos la jerarquía de carpetas antes de escribir código:

```
CV_1_Cifar_10/
├── data/
│   ├── raw/          # CIFAR-10 descargado (intocable, en .gitignore)
│   └── processed/    # features LBP guardadas (regenerable, en .gitignore)
├── src/              # código en módulos por responsabilidad
│   ├── __init__.py   # convierte src en paquete importable
│   ├── __main__.py   # orquestador (llama a los módulos en orden)
│   ├── data.py       # cargar datos y nombres de clases
│   ├── features.py   # preprocesar + extraer LBP
│   ├── train.py      # entrenar (pendiente)
│   └── evaluate.py   # evaluar (pendiente)
├── notebooks/        # experimentación (desechable)
├── models/           # modelos entrenados (regenerable, en .gitignore)
├── results/          # métricas y gráficas
├── README.md         # para humanos
├── requirements.txt  # para máquinas (dependencias con versión)
└── .gitignore        # qué ignora git
```

### Por qué (principios)
- **Separación de responsabilidades:** datos crudos, código, modelos y resultados tienen ciclos de vida distintos; no se mezclan.
- **Regenerable vs no regenerable:** a git va lo que es *fuente* y no se puede regenerar (código, config); se queda fuera lo *derivado* (modelos, features, datos descargados). Pregunta guía: *si borro esta carpeta, ¿puedo regenerarla?*
- **El flujo de datos manda:** la estructura refleja `crudo → procesado → features → modelo → resultados`.
- **Reproducibilidad:** cualquiera debe poder clonar y ejecutar. De ahí `requirements.txt` con versiones fijas y `.gitignore`.

### Conceptos clave
- **`src/` es la fuente, `models/` es un producto de la fuente.** El código es original (no regenerable); el modelo se reentrena. Por eso uno va a git y el otro no.
- **README (humanos) ≠ requirements.txt (máquinas):** las dependencias en prosa no las puede instalar ningún programa; el `requirements.txt` con formato estándar sí (`pip install -r`).
- **Fijar versiones** (`numpy==1.26.4`) evita el "funciona en mi máquina": congela el entorno.

### Cómo funciona `.gitignore`
Git quiere versionar **todo** por defecto. El `.gitignore` es una lista de **patrones** de lo que git debe ignorar (no seguir, no subir, no mostrar como pendiente).

Sintaxis de los patrones:
- **`carpeta/`** — ignora esa carpeta y todo su contenido (la `/` final = carpeta).
- **`*.pyc`** — comodín: ignora *todos* los ficheros con esa extensión. `*` no cruza carpetas (para eso `**`).
- **`# ...`** — comentario (nota para humanos, no es patrón).
- **`!fichero`** — excepción: "esto NO lo ignores", aunque una regla anterior lo ignorara. Rescata un fichero dentro de una carpeta ignorada.
- Las rutas son **relativas a la raíz** (donde está el `.gitignore`).

Matiz clave (sorprende a todos): **el `.gitignore` solo afecta a ficheros que git AÚN no sigue.** Si añadiste un fichero a git *antes* de ignorarlo, seguirá versionándose; para sacarlo hay que hacer `git rm --cached fichero`. Regla: **previene, no cura retroactivamente** → conviene crearlo al principio, antes del primer `git add`.

Comprobación: `git status` lista los ficheros "sin seguir" (untracked). Si el `.gitignore` funciona, `data/raw/`, `data/processed/`, `models/`, etc. **no** aparecen ahí.

Por qué importa aquí: sin él, `git add .` subiría los ~170 MB de CIFAR-10, los `.npy` y los modelos — pesados y regenerables, que no deben ir al historial. Con él, git versiona solo lo *fuente* (código + config).

---

## 2. Empaquetado en Python (src como paquete)

- **Módulo** = un fichero `.py`. **Paquete** = una carpeta con módulos.
- **`__init__.py`** (aunque esté vacío) marca la carpeta como paquete importable. Sin él, `from src.data import ...` puede fallar.
- **`__main__.py`** es el punto de entrada: se ejecuta con `python -m src`. Debe ser un **orquestador corto** que llama a los módulos, no un vertedero con todo el código.
- **Patrón orquestador:** el trabajo real vive en módulos reutilizables; `__main__.py` solo coordina el orden. Ventaja: puedes importar una función suelta desde un notebook para probarla, sin arrastrar todo el pipeline.

### Imports
`from src.data import cargar_cifar10` se lee: del paquete `src`, del fichero `data.py`, tráeme la función `cargar_cifar10`. El nombre debe coincidir **exacto** con el `def`; si no, `ImportError`.

### Convención del guion bajo `_`
- `_cargar_batch` (con `_`) → función **interna** ("cocina"): no se importa desde fuera.
- `cargar_cifar10` (sin `_`) → función **pública** ("menú"): pensada para importarse.
- Es una convención social, no una barrera técnica (Python te deja importarla igual).

---

## 3. Cargar los datos (data.py)

### Qué hicimos
`data.py` con tres funciones: `_cargar_batch` (lee un fichero), `cargar_cifar10` (une los 5 train + test) y `cargar_nombres_clases` (lee los nombres desde `batches.meta`).

### Conceptos del formato CIFAR-10
- **Pickle:** mecanismo de Python para "congelar" (serializar) un objeto a fichero y "descongelarlo" (deserializar) idéntico. CIFAR-10 se guardó como diccionarios pickle.
- **Batch = lote:** las 50.000 imágenes de train vienen en 5 ficheros de 10.000 (`data_batch_1..5`); el test en `test_batch`.
- **Modo binario `'rb'`:** los pickles son bytes crudos, no texto; hay que abrirlos como binario (`read binary`), no como texto.
- **`encoding='bytes'`:** obligatorio en CIFAR-10 porque se guardó con Python 2. Efecto secundario: las claves salen como bytes → `dict[b'data']`, `dict[b'labels']` (la `b` = bytes literal).
- **Forma de los datos:** cada imagen es una fila de **3072 números** = 32×32 píxeles × 3 canales (RGB).
- **Layout de los 3072:** NO están intercalados `[R,G,B,R,G,B...]`. Vienen por bloques: `[1024 R | 1024 G | 1024 B]` (todos los rojos, luego verdes, luego azules).

### Código y decisiones
- **`X` = imágenes de entrada** (lo que observas). **`y` = etiquetas objetivo** (lo que se predice). Analogía examen: X = preguntas, y = respuestas del solucionario. Se devuelven cuatro: `X_train, y_train, X_test, y_test`.
- **Unir batches:** acumular cada trozo en una lista con `.append()`, y al final fusionar con `np.concatenate(...)`. Patrón: *acumula en lista, fusiona una vez al final* (más eficiente que concatenar en cada vuelta).
- **`os.path.join`** para construir rutas (funciona igual en Windows y Linux).
- **`nombres[y[i]]`** traduce número → texto: la lista de nombres está ordenada por clase, así que el número de etiqueta es directamente el índice. Nombres decodificados de bytes con `[n.decode('utf-8') for n in ...]`.

Clases (índice → nombre): `0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck`.

---

## 4. Preprocesado y visualización

### Reconstruir una imagen: `reshape(3,32,32).transpose(1,2,0)`
Dos operaciones distintas encadenadas:
1. **`reshape(3, 32, 32)`** — reorganiza los 3072 números planos en 3 planos de 32×32, *sin cambiar el orden*. Como los datos vienen por bloques de canal, el primer bloque de 1024 cae limpio en el canal R, etc. Resultado: `(canal, alto, ancho)`.
2. **`transpose(1, 2, 0)`** — reordena los ejes a `(alto, ancho, canal)`, que es lo que espera matplotlib. Los números `(1,2,0)` dicen "de dónde viene cada eje nuevo": nuevo eje 0 ← viejo eje 1, etc.

Regla: `reshape` cambia la *forma* (cómo se agrupan); `transpose` cambia el *orden de los ejes* (la perspectiva). Ninguna inventa ni borra datos.

### A escala de grises
- LBP compara **intensidades**, necesita un solo número por píxel → hay que colapsar los 3 canales RGB en 1.
- **Grayscale ≠ blanco y negro:** grises = 0 a 255 con todos los matices (256 niveles); binario = solo 0/1. Queremos grises.
- `rgb2gray` de scikit-image usa una fórmula ponderada (`0.299R + 0.587G + 0.114B`) porque el ojo es más sensible al verde. **Devuelve valores de 0 a 1** (no 0–255): normal, no está roto.
- Para visualizar grises: `plt.imshow(img, cmap='gray')`.

### Notas de matplotlib
- Import correcto: `import matplotlib.pyplot as plt` (las funciones de dibujo viven en el submódulo `pyplot`, no en `matplotlib` a secas).
- `plt.imshow(...)` prepara la imagen; `plt.show()` la muestra. En notebooks se ve sin `show()`, pero fuera de notebooks es obligatorio; además silencia la línea `<matplotlib...AxesImage at 0x...>`.
- Las imágenes se ven pixeladas porque son 32×32 (diminutas); al agrandarlas cada píxel se ve como un cuadrado. Es normal — CIFAR-10 es difícil por su baja resolución.

---

## 5. Extracción de features con LBP

### Idea
LBP describe la **textura** local: para cada píxel compara su intensidad con la de sus vecinos (1 si el vecino es más brillante, 0 si más oscuro) y forma un código binario. El resultado es un "mapa de códigos" del mismo tamaño que la imagen.

### Del mapa LBP al descriptor: el histograma
- El mapa de códigos (32×32) **no sirve directo** para el clasificador: es grande y distinto por imagen.
- Lo resumimos con un **histograma**: cuenta cuántos píxeles hay de cada código → un vector de **longitud fija**.
- Con `method='uniform'` y `P=8` hay **`P+2 = 10`** códigos posibles → descriptor de **10 números**.
- Flujo completo por imagen: `fila (3072) → grises (32×32) → mapa LBP (32×32) → histograma (10)`.

### Parámetros de `local_binary_pattern(gris, P, R, method='uniform')`
- **`P`** = nº de vecinos (típico 8).
- **`R`** = radio, distancia de los vecinos (típico 1).
- **`method='uniform'`** = variante robusta con menos códigos, buena para clasificar.

### Detalles del histograma
- **`lbp.ravel()`** aplana el mapa 2D (32×32) a 1D (1024 valores); `np.histogram` quiere una lista, no una rejilla.
- **`bins=P+2, range=(0, P+2)`** — fijamos casillas y límites **a mano** para que TODAS las imágenes usen exactamente las mismas 10 casillas y sean comparables. La posición 3 debe significar lo mismo en todas.
- **Entrada vs salida:** entran 1024 valores, salen **10** (la longitud la marca `bins`, no el nº de píxeles).
- **`np.histogram` devuelve DOS cosas** (tupla): conteos y bordes. Hay que desempaquetar: `histograma, _ = np.histogram(...)` (el `_` = "esto no lo uso"). O `[...][0]`.
- **Normalizar:** `histograma / histograma.sum()` convierte conteos en proporciones (suman 1). Mejor `.sum()` que `1024` fijo → robusto y sin "números mágicos". En NumPy, dividir un array por un número divide *cada elemento* (operación vectorizada).

### ¿Un histograma más largo (más casillas) sería más preciso?
No necesariamente — hay un compromiso.
- **Más casillas = más detalle**, pero solo hay **1024 píxeles** por imagen para repartir. Con 10 casillas, cada una recibe ~100 (estimación estable); con muchas casillas, la mayoría quedan casi vacías → **ruido** (varían por azar, no por textura real). El descriptor se vuelve inestable: dos imágenes parecidas darían histogramas más distintos.
- **`method='uniform'` reduce a propósito** de 256 códigos posibles (2⁸ con P=8) a solo 10: agrupa los patrones "no uniformes" (fragmentados, casi siempre ruido) en una sola casilla, y conserva los "uniformes" (bordes, esquinas, manchas). Menos casillas *bien elegidas* > muchas casillas ruidosas.
- **Principio bias-variance:** pocas casillas → tosco (sesgo alto); muchas → detallado pero ruidoso y con riesgo de sobreajuste (varianza alta). El óptimo está en medio y depende de cuántos datos hay por imagen.
- **Cómo SÍ ganar más detalle** (si compensa, hay que medirlo): subir `P` (más vecinos → `P+2` casillas), **multi-escala** (varios radios `R` y concatenar), o **LBP por regiones** (dividir la imagen en celdas, un histograma por celda, concatenar → añade información espacial).

### De una imagen a todas: `extraer_features(X)`
- List comprehension: `[extraer_lbp(fila, P, R) for fila in X]` → lista de histogramas.
- `np.array(lista)` **apila** cada histograma como una fila → matriz `(N, 10)`.
- `X_train (50000, 3072)` → `X_train_lbp (50000, 10)`. Compresión brutal quedándose con la textura.

### Guardar el artefacto
- Procesar 60.000 imágenes tarda; sería absurdo repetirlo en cada experimento.
- Se guarda con `np.save("data/processed/X_train_lbp.npy", X_train_lbp)` (`.npy` = formato binario de NumPy, el "pickle" de los arrays).
- Se guardan **features Y etiquetas** en paralelo (el clasificador necesita X e y juntas).
- Va en `data/processed/` (regenerable, en `.gitignore`), no en `raw/` (intocable).
- Se recupera con `np.load(...)` al instante, sin recalcular.

### El formato `.npy` en detalle
- Formato **binario** de NumPy para guardar **un array** por fichero.
- Guarda los datos en bruto **+ una cabecera con metadatos** (`shape`, `dtype`). Por eso `np.load` recupera el array idéntico sin que le digas nada.
- **Ventajas frente a CSV/texto:** fidelidad (valores exactos, sin redondeo), velocidad (no parsea texto), y conserva forma y tipo. **Contra:** no es legible a ojo y es específico de NumPy.
- Es a los arrays lo que el pickle a los diccionarios: un "congelado" fiel. Para varios arrays juntos existe `.npz`.

### Encapsular el preprocesado: `procesado()` (función, no celdas)
- **Por qué una función y no celdas de notebook:** el dato sale igual, pero el *proceso* es mucho más fiable. Los notebooks son frágiles (estado en memoria, orden de ejecución); una función es **reproducible con un solo comando**, sin depender de qué celdas corriste. Regla: *notebook = explorar; `.py` = pipeline oficial.*
- **Estructura** (cargar → extraer → crear carpeta → guardar → [return opcional]):
  ```python
  from src.data import cargar_cifar10   # import de módulo hermano: usa la ruta completa del paquete

  def procesado(ruta_base="data/raw/cifar-10-python", ruta_output="data/processed"):
      X_train, y_train, X_test, y_test = cargar_cifar10(ruta_base)
      X_train_lbp = extraer_features(X_train)     # una llamada por conjunto (no acepta dos a la vez)
      X_test_lbp  = extraer_features(X_test)
      os.makedirs(ruta_output, exist_ok=True)     # np.save NO crea carpetas; hay que asegurarlas
      np.save(os.path.join(ruta_output, "X_train_lbp.npy"), X_train_lbp)  # cada matriz, su PROPIO nombre
      np.save(os.path.join(ruta_output, "X_test_lbp.npy"),  X_test_lbp)
      np.save(os.path.join(ruta_output, "y_train.npy"),     y_train)
      np.save(os.path.join(ruta_output, "y_test.npy"),      y_test)
      # return opcional
  ```
- **Errores que cometimos y hay que evitar:**
  - Import de módulo hermano: `from src.data import ...` (o relativo `from .data import ...`), no `from data import ...` (frágil).
  - Usar el parámetro que defines (`ruta_base`), no una ruta fija a mano.
  - `extraer_features` procesa **un** array → una llamada por conjunto (no `extraer_features(X_train, X_test)`).
  - **Nombres de fichero únicos** por matriz. Guardar las cuatro en la misma ruta las machaca (solo sobrevive la última).
  - `os.makedirs(ruta_output, exist_ok=True)` antes de guardar (np.save no crea carpetas).
- **`return` sí o no:** guardar es el propósito (innegociable). El `return` es *comodidad* (usar en memoria en la misma sesión). Sin `return`, la función devuelve `None` y se usa por su efecto (dejar ficheros); luego se cargan con `np.load`. Para "calcular una vez y trabajar desde `processed`", la versión **sin return** es más coherente (única fuente de verdad = el disco).

### Barra de progreso con `tqdm`
- Con 60.000 imágenes, conviene ver que avanza. `tqdm` "envuelve" el iterable de un bucle y pinta una barra automática (porcentaje, velocidad, tiempo restante).
- Se aplica al **bucle lento** (`extraer_features`), envolviendo lo que recorres:
  ```python
  from tqdm import tqdm
  lista = [extraer_lbp(fila, P, R) for fila in tqdm(X, desc="Extrayendo LBP")]
  ```
  Único cambio: `for fila in X` → `for fila in tqdm(X)`. El `desc="..."` es la etiqueta de la barra.
- No se pone en `extraer_lbp` (una sola imagen = instantáneo); la barra tiene sentido sobre el bucle de *muchas*.
- Es una **dependencia nueva** → `pip install tqdm` y apuntarla en `requirements.txt`.

### Cómo ejecutar `procesado()`
- **Desde notebook:** `from src.features import procesado; procesado()`. Ojo con las rutas relativas: si el notebook corre desde `notebooks/`, pasa `ruta_base="../data/raw/cifar-10-python"` o ajusta `jupyter.notebookFileRoot`.
- **Desde terminal, en la raíz** (recomendado para el pipeline oficial): `python -c "from src.features import procesado; procesado()"`. Al estar en la raíz, las rutas por defecto (sin `../`) funcionan.
- **Futuro:** meter la llamada en `__main__.py` y correr todo con `python -m src`.

---

## 6. Elegir el clasificador: visión clásica vs deep learning

### La pregunta de fondo: ¿no sería mejor deep learning?
Sí, para clasificar CIFAR-10 el deep learning gana **claramente en precisión**. No hay que fingir lo contrario:
- **Pipeline clásico** (LBP + clasificador): ~40–55% de acierto.
- **Red convolucional (CNN)** bien entrenada: ~90%+.

La diferencia es enorme. Pero hacemos el clásico primero por razones que van más allá del número final.

### La diferencia conceptual clave: características *diseñadas* vs *aprendidas*
Es LA distinción que separa los dos mundos:
- **Visión clásica (lo nuestro):** **tú diseñas** el descriptor. Decidiste usar LBP, elegiste `P` y `R`, montaste el histograma. El humano decide qué mirar.
- **Deep learning (CNN):** la red **aprende sola** qué mirar. Le das píxeles crudos y ella descubre los descriptores durante el entrenamiento. La máquina decide qué mirar.

Analogía: la visión clásica es cocinar con receta escrita por un chef (tú); el deep learning es un aprendiz que prueba miles de veces hasta inventar su propia receta. El segundo suele cocinar mejor, pero el primero te enseña *por qué* cada ingrediente importa.

### Por qué hacer el clásico primero (aunque sea menos preciso)
1. **Entiendes qué es una "característica".** Habiendo hecho LBP a mano, cuando llegues a las CNN entenderás qué aprenden sus capas. El clásico da la intuición que hace comprensible el moderno.
2. **Es el baseline honesto.** Sin un punto de referencia simple, no sabes cuánto vale un modelo complejo. Si la CNN saca 90% y LBP saca 45%, sabes que la CNN aporta 45 puntos *reales*.
3. **Ventajas prácticas del clásico:** entrena en segundos (no horas), sin GPU, con pocos datos, y es **interpretable** (puedes explicar sus decisiones). En problemas reales con poco dato o poca compute, a menudo gana.
4. **Es el plan de aprendizaje:** cerrar el clásico y luego comparar con CNN (el "capítulo 2") sobre el mismo dataset es de las mejores formas de aprender qué aporta el deep learning.

### Matiz importante: dónde ocurre la "visión"
La parte de visión por computadora **ya la hiciste**: fue el LBP, convertir píxeles en un descriptor de textura. A partir de ahí cada imagen es un vector de 10 números con su etiqueta. **Elegir entre KNN, Random Forest o SVM ya no es visión — es clasificación estándar de ML.** El clasificador es intercambiable; la "visión" estaba en extraer las features.

### Los clasificadores candidatos (conceptos para diferenciarlos)
Todos reciben lo mismo (vector de features → clase), pero razonan distinto:

| Clasificador | Cómo decide | Fuerte en | Débil en |
|---|---|---|---|
| **KNN** (k vecinos) | Mira las *k* muestras más parecidas y vota la clase mayoritaria | Simple, intuitivo, sin "entrenamiento" real | Lento al predecir (compara con todos), sensible a la escala |
| **Árbol de decisión** | Serie de preguntas sí/no sobre las features | Muy interpretable | Tiende a sobreajustar (memoriza) |
| **Random Forest** | Muchos árboles distintos que votan (ampliación del árbol) | Robusto, poca configuración, no sobreajusta tanto | Menos interpretable que un árbol solo |
| **SVM** | Busca la "frontera" óptima que separa clases | Suele dar la mejor precisión con LBP | Sensible a la escala de features, más lento de entrenar |

Conceptos para distinguirlos:
- **KNN "no entrena":** solo guarda los datos y compara en el momento de predecir (*lazy learning*). Los demás *aprenden* un modelo y luego predicen rápido (*eager learning*).
- **Árbol vs Random Forest:** un árbol solo es frágil (un cambio pequeño lo altera); un bosque promedia muchos árboles → estable. Es el principio de "la sabiduría de la multitud".
- **Escala de las features importa** para KNN y SVM (miden distancias): conviene normalizar con `StandardScaler`. A los árboles/bosques les da igual la escala.

### Cuándo usar cada mundo (regla mental)
- **Clásico** si: pocos datos, poca compute, necesitas interpretar, o quieres un baseline rápido.
- **Deep learning** si: muchos datos, hay GPU, y la precisión máxima es lo que manda.

### Plan
Empezar por un clasificador simple (KNN o Random Forest) para tener un baseline rápido, luego probar SVM y comparar. La elección del clasificador es un experimento: se prueban varios y se mide.

---

## 7. Entrenar, validar y seleccionar el modelo (train.py)

### El patrón universal de scikit-learn: `fit` / `predict`
Todos los clasificadores de scikit-learn se usan igual (interfaz uniforme):
1. **Crear:** `modelo = KNeighborsClassifier(n_neighbors=5)`
2. **Entrenar:** `modelo.fit(X_train, y_train)` — aprende de features + etiquetas.
3. **Predecir:** `modelo.predict(X_test)` — devuelve las clases predichas.

Cambiar de clasificador = cambiar solo el paso 1. Los pasos 2 y 3 son idénticos → el clasificador es **intercambiable**.
- Nombre pip ≠ import: `pip install scikit-learn`, pero `import sklearn`.
- **KNN es *lazy*:** su `fit` solo memoriza (instantáneo); el trabajo ocurre en `predict` (busca vecinos → lento con 50.000 muestras). Los demás modelos son *eager*: `fit` aprende (más lento), `predict` es rápido.

### `entrenar` genérico: el modelo como parámetro (inyección de dependencias)
En vez de que `entrenar` cree el KNN por dentro, **se lo pasas ya creado**:
```python
def entrenar(modelo, X_train, y_train):
    modelo.fit(X_train, y_train)
    return modelo
```
- **Por qué:** `entrenar` deja de estar "casado" con un modelo concreto. Sirve para KNN, RF, SVM... cualquiera con `.fit()`. Funciona gracias a la interfaz uniforme de scikit-learn.
- **Principio:** *inyección de dependencias* — la función recibe lo que necesita en vez de fabricarlo. Da flexibilidad, comparación justa y testeabilidad. Misma familia que DRY y "una función, una responsabilidad".
- **Consecuencia:** los datos se cargan **una vez fuera** (no dentro de `entrenar`), y se reutilizan para todos los modelos. Crear los modelos también se hace fuera (donde experimentas), con sus parámetros.

### La disciplina train/test: el test es sagrado
- El **test solo se usa una vez, al final**, para medir cómo generaliza el modelo con datos que *nunca* ha visto.
- **Nunca** se usa para elegir parámetros ni comparar modelos. Hacerlo es **fuga de datos** (*data leakage*): "estudiar con las preguntas del examen" → nota buena pero mentirosa.
- Regla mental: entrenas y afinas con *train*; el *test* es el examen final, intocable hasta el veredicto.

### Cómo comparar sin tocar el test: validación cruzada (*cross-validation*)
- Problema: si no puedo tocar el test, ¿cómo elijo parámetros? → validación cruzada sobre el **train**.
- **k-fold CV:** divides el train en k trozos (folds, típico 5). Entrenas con k−1 y evalúas con el que sobra; repites rotando. Promedias las k notas → estimación honesta sin tocar el test.
- Analogía: en vez de un simulacro, haces 5 con preguntas distintas y promedias. Más fiable.

### Dos tareas distintas (no confundirlas)
- **Comparar *tipos* de modelo** (KNN vs RF vs SVM) → un **diccionario de modelos**.
- **Afinar *parámetros* de un modelo** (KNN con k=3/5/7) → **GridSearchCV** (prueba todas las combinaciones × CV, elige la mejor).
- **Se combinan:** diccionario de `{nombre: (modelo, rejilla_de_parámetros)}`, GridSearchCV en cada uno, y comparas a los ganadores.
  ```python
  modelos = {
      "knn": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7]}),
      "rf":  (RandomForestClassifier(), {"n_estimators": [100, 200]}),
  }
  ```

### Flujo completo de selección de modelo
1. Train/test separados (ya hechos).
2. Sobre **train**: GridSearchCV (con CV) por cada modelo → mejores parámetros de cada tipo.
3. **Comparar** los ganadores entre sí.
4. **Solo al final:** el mejor se enfrenta al **test** una vez → métrica honesta.
5. **Guardar** el modelo ganador (con `joblib`, en `models/`).

### Escala de las features
- KNN y SVM miden **distancias** → les afecta la escala; conviene `StandardScaler`. (Nuestros histogramas LBP ya están normalizados a proporciones, así que están en escala parecida, pero tenerlo presente.)
- Árboles y Random Forest son indiferentes a la escala.

---

## 8. Trabajar con notebooks (lecciones prácticas)

- **Lánzalo desde la raíz del proyecto**, no desde `notebooks/`, para que se vean `src/` y `data/`. En VSCode: ajustar `jupyter.notebookFileRoot` a `${workspaceFolder}` lo resuelve para siempre.
- **Arreglo rápido del path:** `import sys; sys.path.append("..")` antes de importar `src` (frágil, depende del nivel).
- **Autoreload:** `%load_ext autoreload` + `%autoreload 2` para que el notebook use la versión nueva de los módulos al editarlos.
- **El estado en memoria puede desincronizarse:** las variables solo existen si ejecutaste su celda; el orden de ejecución importa (no el orden en pantalla). Ante errores raros ("X no definido", "plt sin atributo"), reflejo: **Restart & Run All**.
- **Higiene:** un notebook es una historia; borra las celdas-experimento que ya no aportan. Separa experimentos por notebook (`prueba_carga.ipynb`, `pruebas_lbp.ipynb`).
- **Notebooks = explorar/probar/visualizar (desechable). Código `.py` = pipeline oficial y reproducible.** Lo que funciona en el notebook, se "gradúa" a una función en `src/`.

---

## 9. Entornos de Python y dependencias

- **Un "entorno" es una caja de herramientas de Python** con su propio intérprete y sus propias librerías instaladas. Puedes tener varios (conda `base`, un venv, el Python del sistema...), cada uno con distintas librerías.
- **El notebook y la terminal pueden usar entornos DISTINTOS.** Nos pasó: `skimage` estaba instalado en el entorno del notebook (kernel conda `base`) pero NO en el `python` de PowerShell → `ModuleNotFoundError: No module named 'skimage'` al ejecutar desde terminal, aunque el notebook funcionaba.
- **Cómo saber qué entorno usas:** `import sys; print(sys.executable)` — imprime la ruta del intérprete. Si notebook y terminal dan rutas distintas, son entornos distintos.
- **Soluciones:** instalar la librería en el entorno de la terminal (`pip install scikit-image`), o activar el mismo entorno del notebook (`conda activate base`) antes de ejecutar.
- **Nombre de pip ≠ nombre de import:** se instala `pip install scikit-image` (con guion) pero se importa `import skimage`. Pasa con varias librerías; no asumas que coinciden.
- **Aquí se ve para qué sirve `requirements.txt`:** con las dependencias declaradas, en *cualquier* entorno basta `pip install -r requirements.txt` para replicarlo. Es la cura contra el "funciona en mi máquina".

---

## 10. Fundamentos de Python que han aparecido

- **`with open(ruta, 'rb') as f:`** — abre el fichero como `f` y lo **cierra solo** al salir del bloque (context manager). Más corto y seguro que `open`/`close` a mano.
- **Indentación (sangrado)** = define qué líneas pertenecen a un bloque (dentro de `with`, `for`, `def`). No es decorativa: `pickle.load` va indentada bajo el `with` porque debe ejecutarse con el fichero abierto.
- **`:` al final** de `def`, `for`, `with`, `if` — abre el bloque. Olvidarlos = `SyntaxError`.
- **f-string** (`f"data_batch_{i}"`) = fabricar texto con variables dentro de `{}`. Sin `{}`, la `f` sobra.
- **Indexación `[]`** (`X_train[i]`) = sacar el elemento i de un array/lista. ⚠️ No confundir con f-string: `f"X_train_{i}"` crea el *texto* "X_train_1", no accede al dato.
- **Parámetro vs argumento:** el parámetro (`def a_gris(fila)`) es el "hueco"; el argumento (`a_gris(X_train[0])`) es lo que metes al llamar. El nombre del parámetro debe usarse *exacto* dentro (`fila` ≠ `filas`).
- **Desempaquetado** (`img, lab = ...`): una función que devuelve varias cosas se recoge en varias variables. `_` para las que no usas.
- **Nombres de librería son fijos y en inglés:** `np.histogram`, no `np.histograma`. Tus variables sí las nombras libremente.
- **Índices empiezan en 0:** "las primeras N" es `range(N)` (0..N-1), no `range(1, N+1)` (cuidado con el *off-by-one*).
- **Evita "números mágicos":** calcula el valor de los datos (`histograma.sum()`) en vez de fijarlo a mano (`1024`).
- **Función sin `return` devuelve `None`:** se ejecuta por su *efecto secundario* (guardar, dibujar, imprimir), no por lo que devuelve. Válido y común (p. ej. `procesado()` sin return).
- **`os.makedirs(ruta, exist_ok=True)`:** crea la carpeta (y las intermedias). `exist_ok=True` = "si ya existe, no des error". Necesario porque `np.save` no crea carpetas.
- **List comprehension:** `[transformación for x in lista]` = versión corta de un bucle que construye una lista. Equivale a `for` + `.append()`.

---

## Buenas prácticas transversales (repetidas por importantes)
- **DRY (Don't Repeat Yourself):** si una lógica se repite (p. ej. el reshape), ponla en una función y llámala. Se cambia en un sitio.
- **Una función, una responsabilidad:** `_cargar_batch` lee UN fichero; `cargar_cifar10` orquesta los cinco.
- **Nombrar bien = documentar:** un buen nombre (singular si es uno, que diga qué contiene) evita comentarios.
- **Comentar el qué y el porqué**, no solo repetir el código.
- **No dejar que una fricción técnica menor dicte la arquitectura** (p. ej. no mover notebooks a la raíz solo por el import; resolver el import y mantener la estructura limpia).

---

## Estado del proyecto (balance)

### ✅ Completado
- Estructura del proyecto montada y coherente.
- `data.py`: `_cargar_batch`, `cargar_cifar10`, carga de nombres de clases.
- `features.py`: `a_gris`, `extraer_lbp`, `extraer_features`, `procesado` (con `tqdm`).
- Features generadas: los 4 `.npy` en `data/processed/cifar-10-processed/` (~5 MB).
- `train.py`: función `entrenar(modelo, X, y)` genérica (inyección de dependencias).
- Guía de aprendizaje (este documento).

### 🔧 En curso
- Fase 4 (entrenamiento): `KNN_pruebas.ipynb` creado pero vacío. Falta cargar features y entrenar el primer KNN.

### ⚠️ Puntos a mejorar / deuda técnica
- [ ] **`__main__.py` roto:** importa `calcular_lbp` (no existe → es `extraer_features`) y `evaluar` (aún no escrita). Hay que actualizarlo cuando el pipeline esté completo.
- [ ] **`requirements.txt` vacío:** rellenar con dependencias + versiones (numpy, scikit-image, scikit-learn, matplotlib, tqdm, ipykernel...). Comando útil: `pip freeze > requirements.txt` (o listarlas a mano).
- [ ] **`.gitignore` vacío:** añadir `data/raw/`, `data/processed/`, `models/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc`.
- [ ] **`README.md` vacío:** portada (qué es, cómo instalar, cómo ejecutar).
- [ ] **Notebooks con restos:** celdas `sys.path` duplicadas y `entrenar` redefinida en `pruebas_lbp.ipynb` (mejor `from src.train import entrenar`).
- [ ] **Nombre/visibilidad:** `_carga_etiquetas` → renombrar a `cargar_nombres_clases` (pública, sin `_`) si se usa desde fuera.

### 📋 Pendiente de terminar
- [ ] Fase 4: entrenar KNN → diccionario de modelos + GridSearchCV (con CV) → elegir el mejor → guardar en `models/` con `joblib`.
- [ ] Fase 5 (`evaluate.py`, vacío): accuracy, matriz de confusión, informe por clase, análisis de errores.
- [ ] Experimentar: parámetros de LBP (`P`, `R`, `method`) y comparar contra el baseline.
- [ ] (Opcional) Baseline vs CNN como "capítulo 2".

---

## Recursos y enlaces para aprender

### El dataset
- **CIFAR-10 (página oficial, Alex Krizhevsky):** https://www.cs.toronto.edu/~kriz/cifar.html — descripción, formato de los batches, cómo se guardó.

### Librerías que usamos (documentación oficial)
- **NumPy:** https://numpy.org/doc/stable/ — arrays, `reshape`, `transpose`, `concatenate`, `histogram`, `save`/`load`. Tutorial de iniciación: https://numpy.org/doc/stable/user/absolute_beginners.html
- **scikit-image — LBP:** API `local_binary_pattern`: https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern · Ejemplo guiado de LBP: https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_local_binary_pattern.html
- **scikit-image — color/rgb2gray:** https://scikit-image.org/docs/stable/api/skimage.color.html
- **matplotlib (pyplot):** https://matplotlib.org/stable/tutorials/introductory/pyplot.html
- **scikit-learn (clasificadores, próxima fase):** https://scikit-learn.org/stable/ · Guía "elige tu estimador": https://scikit-learn.org/stable/tutorial/machine_learning_map/index.html
- **tqdm:** https://github.com/tqdm/tqdm

### Conceptos de fondo
- **LBP (artículo original, Ojala et al. 2002):** "Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns" — buscar en Google Scholar; es la referencia canónica del método.
- **Bias-variance tradeoff:** https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html
- **Entornos de Python:** venv oficial https://docs.python.org/3/library/venv.html · conda https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html
- **Estructura de proyectos de datos (inspiración):** Cookiecutter Data Science https://cookiecutter-data-science.drivendata.org/ — plantilla estándar de la que nuestra estructura es una versión simplificada.

---

## Ideas y formas alternativas (para experimentar más adelante)

Ninguna es "obligatoria"; son caminos para mejorar o comparar. La regla de oro: **medir, no asumir** — probar el cambio y ver si sube la precisión de verdad.

### Mejorar el descriptor de textura
- **Ajustar `P` y `R`** del LBP y comparar accuracy (p. ej. `P=16, R=2`).
- **LBP multi-escala:** calcular con varios radios y **concatenar** los histogramas → captura textura fina y gruesa.
- **LBP por regiones (con rejilla):** dividir la imagen en celdas (p. ej. 4×4), un histograma por celda, concatenar → añade *dónde* está cada textura, no solo cuánta. Es como se usa LBP en reconocimiento facial.
- **Combinar descriptores:** unir el histograma LBP con otros (HOG para forma, histograma de color) en un solo vector. Suele ayudar porque describen cosas distintas.

### Alternativas al LBP (otros descriptores clásicos)
- **HOG (Histogram of Oriented Gradients):** describe forma/contornos por orientación de gradientes. `skimage.feature.hog`.
- **Histograma de color:** simple pero sorprendentemente útil en CIFAR-10 (los colores discriminan clases).
- **Filtros de Gabor, GLCM:** otras familias de descriptores de textura.

### Sobre el pipeline
- **Normalizar/estandarizar features** antes del clasificador (`StandardScaler` de scikit-learn) — importante para KNN y SVM.
- **Validación cruzada** en vez de un solo train/test, para estimaciones más fiables.
- **Búsqueda de hiperparámetros** (`GridSearchCV`) para afinar el clasificador y los parámetros de LBP juntos.

### El salto natural (fuera de visión clásica)
- **Redes convolucionales (CNN):** el enfoque moderno para CIFAR-10, que *aprende* los descriptores en vez de diseñarlos a mano (LBP). Es el contraste perfecto para entender qué aporta el deep learning frente a la visión clásica. Buen "capítulo 2" del proyecto una vez cerremos el clasificador clásico.
