"""Correlaciones y PCA (formato 5.e). KMO y Bartlett calculados a mano (sin factor_analyzer)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def bartlett(df):
    """H0: la matriz de correlación es la identidad (las variables no se relacionan)."""
    n, p = df.shape
    R = np.corrcoef(df.to_numpy(), rowvar=False)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
    gl = p * (p - 1) / 2
    return chi2, gl, 1 - stats.chi2.cdf(chi2, gl)


def kmo(df):
    """Kaiser-Meyer-Olkin global: >0.6 aceptable para PCA/factorial."""
    R = np.corrcoef(df.to_numpy(), rowvar=False)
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
