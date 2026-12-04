"""K-Means (objetivo 2 de la Tarea 1): codo, silueta y comparación con Ward."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def barrido_k(X, ks=range(2, 9), semilla=42):
    """Inercia (codo) y silueta para cada k. n_init=20 para evitar mínimos locales malos."""
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=semilla).fit(X)
        filas.append({"k": k, "inercia": km.inertia_,
                      "silueta": silhouette_score(X, km.labels_)})
    return pd.DataFrame(filas)


def ajustar(X, k, semilla=42):
    km = KMeans(n_clusters=k, n_init=20, random_state=semilla).fit(X)
    return km, km.labels_


def comparar_con(etiquetas_a, etiquetas_b):
    return adjusted_rand_score(etiquetas_a, etiquetas_b)
