import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_val_predict

from src.preparacao import VALIDACAO

PRECISAO_MINIMA = 0.5

def escolher_limiar(pipeline, X_treino, y_treino):
    probabilidades = cross_val_predict(
        pipeline, X_treino, y_treino, cv=VALIDACAO, method="predict_proba"
    )[:, 1]
    precisao, revocacao, limiares = precision_recall_curve(y_treino, probabilidades)
    validos = np.flatnonzero(precisao[:-1] >= PRECISAO_MINIMA)
    i = validos[np.argmax(revocacao[validos])]
    return limiares[i], precisao[i], revocacao[i]