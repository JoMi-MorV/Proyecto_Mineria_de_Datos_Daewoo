"""Pronóstico de Usage_kWh a distintos horizontes, con líneas base y varias métricas.

Idea central: un modelo solo "sirve" si le gana a una línea base trivial.
 - Persistencia:       Usage(t+h) ≈ Usage(t)        (el consumo no cambia)
 - Estacional (24 h):  Usage(t+h) ≈ Usage(t+h-24h)  (mismo momento de ayer)
Se entrena con ene–sep y se prueba con oct–dic (corte cronológico, sin mezclar el tiempo).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from clustering.preparacion import (USAGE, cargar_dataset_limpio,  # noqa: E402
                                    preparar_regresion, split_cronologico)

PASOS_DIA = 96  # 96 pasos de 15 min = 24 h
SEMILLA = 42


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y, p):
    """Error absoluto total / consumo total. Estable aunque haya consumos ~0."""
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)))


def mape(y, p):
    """MAPE solo sobre y>0 (con y=0 es infinito). Se reporta para mostrar su problema."""
    m = y > 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])))


METRICAS = {"MAE": mae, "RMSE": rmse, "WAPE": wape, "MAPE": mape}


def metricas(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {k: f(y, p) for k, f in METRICAS.items()}


def lineas_base(X, horizonte):
    """Predicciones de las dos líneas base alineadas con X (usa columnas Usage_*)."""
    persist = X["Usage_actual"].to_numpy()
    # Usage(t+h-96): equivale a rezago (96-h) de Usage(t). Con rezagos (1,2,4,96) solo
    # hay t-96 => para h=0 sería t-96; para h>0 se arma aparte en correr_horizonte.
    return {"Persistencia": persist}


def _modelos():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=5000)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15, weights="distance")),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.5)),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                               n_jobs=-1, random_state=SEMILLA),
    }


def correr_horizonte(df, horizonte, svr_max=8000):
    """Corre línea base + modelos para un horizonte (en pasos de 15 min). Devuelve (tabla, preds)."""
    rez = (1, 2, 4, 96)
    X, y, fechas = preparar_regresion(df, horizonte=horizonte, rezagos=rez)
    # Línea base estacional: consumo en el instante objetivo de ayer = Usage(t+h-96)
    serie = df.set_index("date")[USAGE]
    ayer = serie.reindex(fechas - pd.Timedelta(days=1)).to_numpy()
    X = X.copy()
    X["_ayer"] = ayer
    ok = ~np.isnan(X["_ayer"].to_numpy())
    X, y, fechas = X[ok], y[ok], fechas[ok]
    Xtr, Xte, ytr, yte = split_cronologico(X, y, fechas)
    base_ayer = Xte["_ayer"].to_numpy()
    base_pers = Xte["Usage_actual"].to_numpy()
    Xtr, Xte = Xtr.drop(columns="_ayer"), Xte.drop(columns="_ayer")

    filas, preds = [], {"real": yte.to_numpy(), "fecha": fechas[(fechas >= "2018-10-01").to_numpy()].to_numpy()}
    for nom, p in [("Persistencia", base_pers), ("Estacional 24 h", base_ayer)]:
        filas.append({"horizonte": horizonte, "modelo": nom, **metricas(yte, p)})
        preds[nom] = p
    for nom, m in _modelos().items():
        if nom == "SVR (RBF)" and len(Xtr) > svr_max:   # SVR es O(n²): submuestreo uniforme
            idx = np.linspace(0, len(Xtr) - 1, svr_max).astype(int)
            m.fit(Xtr.iloc[idx], ytr.iloc[idx])
        else:
            m.fit(Xtr, ytr)
        p = np.clip(m.predict(Xte), 0, None)
        filas.append({"horizonte": horizonte, "modelo": nom, **metricas(yte, p)})
        preds[nom] = p
        if nom == "Random Forest":
            preds["_importancias"] = dict(zip(Xtr.columns, m.feature_importances_))
    return pd.DataFrame(filas), preds


def correr_todo(horizontes=(1, 4, 16, 96)):
    df = cargar_dataset_limpio()
    tablas, todos = [], {}
    for h in horizontes:
        t, p = correr_horizonte(df, h)
        tablas.append(t)
        todos[h] = p
    return pd.concat(tablas, ignore_index=True), todos
