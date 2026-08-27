import sklearn

def entrenar(modelo, X_train, y_train):
    modelo.fit(X_train, y_train)
    return modelo
