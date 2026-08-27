import numpy as np
import os
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern
from tqdm import tqdm


# Funcion para pasar las imagenes a gris con metodo rgb2gray
def a_gris(fila):
    imagen_ordenada = fila.reshape(3,32,32).transpose(1,2,0)
    imagen_gris = rgb2gray(imagen_ordenada)
    return imagen_gris

# Funcion para usar LBP y pasar a histograma para futuro uso en modelo
def extraer_lbp(fila, P=8, R=1):
    # reutilizamos funcion anterior
    gris = a_gris(fila)
    lbp = local_binary_pattern(gris, P, R, method='uniform')
    #
    histograma, _ = np.histogram(lbp.ravel(), bins=P+2, range =(0, P+2))
    #
    histograma = histograma / histograma.sum()
    return histograma

# 
def extraer_features(X, P=8, R=1):
    #
    lista = [extraer_lbp(fila, P, R) for fila in tqdm(X, desc="Extrayendo LBP")]
    #
    matriz_histograma = np.array(lista)
    #
    return matriz_histograma
        
# Procesamiento de las imagenes y guardado en datos procesados mediante funciones anteriores
# Llamamos a la funcion de cargar datos, declaramos dos rutas, input output
from src.data import cargar_cifar10
def procesado(ruta_base="data/raw/cifar-10-python", ruta_output="data/processed/cifar-10-processed"):
    # Carga de datos crudos
    X_train, y_train, X_test, y_test = cargar_cifar10(ruta_base)
    # Extraccion features de X_train y x_test, para modelo
    X_test_lbp = extraer_features(X_test)
    X_train_lbp = extraer_features(X_train)
    # guardar matrices con np.save, en formato .npy (formato numpy para guardar array)
    np.save(os.path.join(ruta_output, "X_test_lbp.npy"), X_test_lbp) 
    np.save(os.path.join(ruta_output, "X_train_lbp.npy"), X_train_lbp)
    np.save(os.path.join(ruta_output, "y_test.npy"), y_test)
    np.save(os.path.join(ruta_output, "y_train.npy"), y_train)
    