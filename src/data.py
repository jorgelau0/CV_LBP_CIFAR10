# Libreria para tratar archivos "pickled"
import pickle
import numpy as np
import os


# Funcion para cargar un unico batch, mirar ruta! (Función de uso interno por eso _cargar...)
def _cargar_batch(ruta="data/raw/cifar-10-python/data_batch_1"):
    # Abre la ruta y le decimos como abrirlo rb (read bytes) lo guarda en variable llamada "f"
    with open(ruta, 'rb') as f:
        # "Descongelar" diccionario con todos los datos, con función de carga libreria pickle, se le asigna tipo de dato y la f es la variable donde guardamos anteriormente
        dict_data = pickle.load(f,encoding='bytes')
    # sacamos la clave del diccionario data y labels indicandole el tipo de dato "b" y lo guardamos en images
    images = dict_data[b'data']
    labels = dict_data[b'labels']
    # Devuelve images y labels 
    return images, labels


# Función para cargar todos los batchs (Función de uso publico, pensada para ser importada y usada desde el orquestador __main__.py)
def cargar_cifar10(ruta_base="data/raw/cifar-10-python"):
    # Creamos listas donde guardamos todas las imagenes y labels de los batchs
    list_images = []
    list_labels = []
    # Bucle para cargar batch y juntarlos en las variables anteriores
    for i in range (1,6):
        # Variable ruta para usarla en función auxilar, la i recorre del 1 al 5 rellenando el ultimo campo gracias al f"string" que permite el uso de {} y asi manipular el string
        ruta = os.path.join(ruta_base, f"data_batch_{i}")
        # Uso de la función auxiliar con variables en orden (0,1) y variable ruta con el f-string
        img, lab = _cargar_batch(ruta)
        # Metodo .append para ir añadiendo cada "trozo" en la lista
        list_images.append(img)
        list_labels.append(lab)
    # Separamos en X e Y para entrenamiento, X imagenes entrada, Y labels objetivo, une las variables de las listas con metodo np.concatenate
    X_train = np.concatenate(list_images)
    y_train = np.concatenate(list_labels)

    # Creamos ruta para test
    ruta_test = os.path.join(ruta_base,"test_batch")
    # Cargamos los datos a X e Y test, imagenes en array Y en lista, convertimos a array con metodo np.array
    X_test, y_test= _cargar_batch(ruta_test)
    y_test = np.array(y_test)

    # Devuelve los datos preparados para modelo
    return X_train, y_train, X_test, y_test


# Funcion para cargar las etiquetas de las imagenes
def carga_nombres_clases(ruta_base="data/raw/cifar-10-python"):
    ruta = os.path.join(ruta_base, "batches.meta")
    with open(ruta, "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    # Lista para guardar etiquetas
    nombres = [n.decode('utf-8') for n in meta[b'label_names']]
    # Devuelve los nombres de cada imagen
    return nombres