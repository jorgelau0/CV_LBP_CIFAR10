"""Orquestador del pipeline. Ejecuta todo con:  python -m src

Nota: por ahora solo la fase de datos/features está completa.
El entrenamiento y la evaluación se irán conectando aquí a medida
que train.py y evaluate.py estén listos como flujo de principio a fin.
"""

from src.features import procesado


def main():
    # 1. Cargar datos crudos + extraer features LBP + guardar en data/processed/
    procesado()

    # 2. TODO: entrenar el clasificador (src.train) sobre las features guardadas
    #    p. ej. cargar los .npy con np.load, crear el modelo y llamar a entrenar(...)

    # 3. TODO: evaluar (src.evaluate) el modelo entrenado sobre el test
    #    accuracy, matriz de confusión, informe por clase


if __name__ == "__main__":
    main()
