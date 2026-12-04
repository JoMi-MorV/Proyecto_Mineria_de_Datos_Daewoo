"""Análisis factorial del informe (sección 5.5): pruebas de adecuación, PCA, comunalidades y varimax.

Niveles que cubre (rúbrica de la Semana 6):
  1. Matriz de correlaciones y su determinante (determinante muy bajo: hay intercorrelaciones altas).
  2. Prueba de esfericidad de Bartlett (H0: la matriz de correlaciones es la identidad).
  3. Índice KMO global (criterio del curso: 0,5 o más es aceptable; 0,75 o más es bueno).
  4. Extracción de componentes (PCA sobre variables estandarizadas) y cargas.
  5. Comunalidades (varianza de cada variable explicada por los componentes retenidos).
  6. Rotación varimax, para interpretar los factores.
KMO y Bartlett se calculan a mano (sin factor_analyzer).
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def matriz_correlacion(df):
    return np.corrcoef(df.to_numpy(), rowvar=False)


def determinante(df):
    """Determinante de la matriz de correlaciones (cercano a 0 = variables muy correlacionadas)."""
    return float(np.linalg.det(matriz_correlacion(df)))


def bartlett(df):
    """H0: la matriz de correlación es la identidad (las variables no se relacionan)."""
    n, p = df.shape
    R = matriz_correlacion(df)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
    gl = p * (p - 1) / 2
    return chi2, gl, 1 - stats.chi2.cdf(chi2, gl)


def kmo(df):
    """Kaiser-Meyer-Olkin global. Criterio del curso: >= 0,5 aceptable; >= 0,75 bueno."""
    R = matriz_correlacion(df)
    iR = np.linalg.pinv(R)
    D = np.sqrt(np.outer(np.diag(iR), np.diag(iR)))
    P = -iR / D
    np.fill_diagonal(R, 0); np.fill_diagonal(P, 0)
    return (R ** 2).sum() / ((R ** 2).sum() + (P ** 2).sum())


def pca(df, n=None):
    Z = StandardScaler().fit_transform(df)
    m = PCA(n_components=n).fit(Z)
    cargas = pd.DataFrame(m.components_.T * np.sqrt(m.explained_variance_),
                          index=df.columns,
                          columns=[f"PC{i+1}" for i in range(m.n_components_)])
    return m, cargas


def autovalores(df):
    """Autovalores de la matriz de correlaciones, de mayor a menor (criterio de Kaiser: > 1)."""
    return np.sort(np.linalg.eigvalsh(matriz_correlacion(df)))[::-1]


def comunalidades(cargas, n):
    """Suma de cargas al cuadrado de cada variable en los primeros n componentes."""
    return (cargas.iloc[:, :n] ** 2).sum(axis=1)


def varimax(cargas, max_iter=100, tol=1e-8):
    """Rotación varimax (Kaiser, 1958) de una matriz de cargas (variables x factores)."""
    L = cargas.to_numpy()
    p, k = L.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(axis=0)) / p))
        R = u @ vt
        d_nuevo = s.sum()
        if d != 0 and d_nuevo < d * (1 + tol):
            break
        d = d_nuevo
    return pd.DataFrame(L @ R, index=cargas.index, columns=[f"F{i+1}" for i in range(k)])
