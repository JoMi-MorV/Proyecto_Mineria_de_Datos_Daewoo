"""Herramientas del agente: funciones deterministas que envuelven los modelos del proyecto.

El LLM (o el modo de reglas) NO calcula nada: solo decide qué herramienta llamar y
redacta la respuesta. Los números salen siempre de los modelos entrenados.

Horizontes soportados: 1, 4 y 24 horas (4, 16 y 96 pasos de 15 minutos).
Los modelos de cada horizonte se entrenan la primera vez que se piden (con ene–sep).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/
from clustering.preparacion import USAGE, cargar_dataset_limpio, preparar_regresion  # noqa: E402
from modelos_aprendizaje import pronostico as pr  # noqa: E402

PASOS_POR_HORA = 4
HORAS_VALIDAS = (1, 4, 24)
# Hiperparámetros del Random Forest elegidos en la Tarea 4 (validación cruzada temporal, solo con
# entrenamiento): max_depth=None, max_features=0,5, min_samples_leaf=5 y 200 árboles.
MEJORES_RF = dict(n_estimators=200, max_depth=None, max_features=0.5, min_samples_leaf=5)
UMBRAL_ALERTA = 0.35          # prob. de carga máxima desde la cual se emite alerta
FRANJA_PICO = (10, 19)        # horas en que se concentra la carga máxima (Tarea 5: 93 % de las alertas de entrenamiento)


def acciones_recomendadas(nivel, horas, hora_objetivo):
    """Acciones preventivas según el nivel de alerta, el margen de anticipación y la hora objetivo.

    Son reglas fijas y explícitas (no las genera el modelo de lenguaje): el sistema solo decide
    *cuándo* recomendarlas a partir de la probabilidad de carga máxima pronosticada.
    """
    if nivel == "NORMAL":
        return []
    en_franja = FRANJA_PICO[0] <= hora_objetivo < FRANJA_PICO[1]
    if nivel == "VIGILANCIA":
        acc = ["Mantener el escalonamiento de equipos y evitar sumar nuevos arranques de alta carga."]
    elif horas == 1:
        acc = ["Margen corto (1 h): diferir ahora los arranques de hornos y equipos de alta carga que aún no parten.",
               "Posponer las tareas no críticas hasta que pase el pico."]
    elif horas == 4:
        acc = ["Reprogramar las tareas flexibles fuera de la hora del pico.",
               "Escalonar el encendido de hornos y equipos de alta carga para que no coincidan."]
    else:
        acc = ["Incorporar el pico esperado en la programación de producción del día.",
               "Planificar el escalonamiento del encendido de equipos y reprogramar las tareas flexibles."]
    if en_franja:
        acc.append(f"La hora objetivo cae entre las {FRANJA_PICO[0]} y las {FRANJA_PICO[1]} h, franja donde "
                   "se concentra históricamente la carga máxima.")
    return acc


class SistemaEnergia:
    """Entrena (con ene–sep) un clasificador de carga y un regresor de consumo por horizonte."""

    def __init__(self, df=None):
        self.df = cargar_dataset_limpio() if df is None else df
        self.serie = self.df.set_index("date")
        self._clf, self._Xc, self._reg, self._Xr = {}, {}, {}, {}
        self.horas_entrenadas = set()
        self._preparar(1)                       # el horizonte de 1 h se entrena de inmediato

    # ------------------------------------------------------------------ modelos
    def _h(self, horas):
        horas = int(horas)
        if horas not in HORAS_VALIDAS:
            raise ValueError(f"Horizonte no soportado: {horas} h. Usa 1, 4 o 24.")
        return horas

    def _preparar(self, horas):
        horas = self._h(horas)
        if horas in self.horas_entrenadas:
            return
        pasos = horas * PASOS_POR_HORA
        X_tr, X_te, y_tr, _, _ = pr.preparar_pronostico(self.df, pasos)
        self._Xc[horas] = pd.concat([X_tr, X_te]).sort_index()
        self._clf[horas] = pr._rf(MEJORES_RF).fit(X_tr, y_tr)
        X, y, f = preparar_regresion(self.df, horizonte=pasos)
        m = (f < "2018-10-01").to_numpy()
        self._reg[horas] = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                 random_state=42).fit(X[m], y[m])
        Xr = X.copy(); Xr.index = self.df.loc[X.index, "date"].to_numpy()
        self._Xr[horas] = Xr
        self.horas_entrenadas.add(horas)

    def _ts(self, ts, horas):
        self._preparar(horas)
        t = pd.Timestamp(ts).round("15min")
        if t not in self._Xc[horas].index or t not in self._Xr[horas].index:
            xs = self._Xc[horas].index
            raise ValueError(f"Sin datos para {t}. Rango válido: {xs.min()} a {xs.max()}.")
        return t

    # ------------------------------------------------------------------ herramientas
    def consultar_estado(self, ts) -> dict:
        """Estado observado en el instante ts."""
        t = self._ts(ts, 1); r = self.serie.loc[t]
        return {"instante": str(t), "consumo_kWh": float(r[USAGE]), "carga_actual": r["Load_Type"],
                "factor_potencia_inductivo": float(r["Lagging_Current_Power_Factor"]),
                "tipo_dia": r["WeekStatus"], "dia": r["Day_of_week"]}

    def pronosticar_carga(self, ts, horas=1) -> dict:
        """Nivel de carga esperado dentro de `horas` horas (1, 4 o 24), con probabilidades."""
        horas = self._h(horas); t = self._ts(ts, horas)
        p = self._clf[horas].predict_proba(self._Xc[horas].loc[[t]])[0]
        prob = dict(zip(self._clf[horas].classes_, np.round(p, 3)))
        return {"instante": str(t), "instante_objetivo": str(t + pd.Timedelta(hours=horas)),
                "horizonte": f"{horas} h", "carga_esperada": max(prob, key=prob.get),
                "probabilidades": {k: float(v) for k, v in prob.items()}}

    def pronosticar_consumo(self, ts, horas=1) -> dict:
        """Consumo esperado (kWh por intervalo de 15 min) dentro de `horas` horas (1, 4 o 24)."""
        horas = self._h(horas); t = self._ts(ts, horas)
        v = float(max(self._reg[horas].predict(self._Xr[horas].loc[[t]])[0], 0))
        return {"instante": str(t), "instante_objetivo": str(t + pd.Timedelta(hours=horas)),
                "horizonte": f"{horas} h", "consumo_esperado_kWh": round(v, 2),
                "unidad": "kWh consumidos en el intervalo de 15 min del instante objetivo (no es un total acumulado)"}

    def generar_alerta(self, ts, horas=1) -> dict:
        """Alerta operativa si la probabilidad de carga máxima dentro de `horas` horas supera el umbral."""
        horas = self._h(horas); t = self._ts(ts, horas)
        pc = self.pronosticar_carga(t, horas)["probabilidades"].get("Maximum_Load", 0.0)
        actual = self.serie.loc[t, "Load_Type"]
        if pc >= UMBRAL_ALERTA and actual != "Maximum_Load":
            nivel, msg = "ALERTA", f"Posible subida a carga máxima en {horas} h (prob. {pc:.0%})."
        elif pc >= UMBRAL_ALERTA:
            nivel, msg = "VIGILANCIA", f"Ya en carga máxima y se mantiene en {horas} h (prob. {pc:.0%})."
        else:
            nivel, msg = "NORMAL", f"Sin riesgo relevante de carga máxima en {horas} h (prob. {pc:.0%})."
        objetivo = t + pd.Timedelta(hours=horas)
        return {"instante": str(t), "instante_objetivo": str(objetivo),
                "horizonte": f"{horas} h", "nivel": nivel,
                "prob_carga_maxima": round(pc, 3), "mensaje": msg,
                "acciones": acciones_recomendadas(nivel, horas, objetivo.hour)}

    def herramientas(self) -> dict:
        return {"consultar_estado": self.consultar_estado, "pronosticar_carga": self.pronosticar_carga,
                "pronosticar_consumo": self.pronosticar_consumo, "generar_alerta": self.generar_alerta}
