"""Agente: modo de reglas (sin internet ni API key) y modo LangChain (con cualquier LLM)."""
import re
import unicodedata

import pandas as pd

from .herramientas import SistemaEnergia

_FECHA = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2})")
_HORAS = re.compile(r"(\d{1,2})\s*(?:h\b|hr|hora)")


class AgenteReglas:
    """Reemplaza al LLM con reglas simples: detecta la intención y el instante, llama la herramienta.

    Sirve como demo sin API key y como prueba de que las herramientas funcionan.
    """

    def __init__(self, sistema: SistemaEnergia):
        self.s = sistema

    def _instante(self, texto):
        m = _FECHA.search(texto)
        if not m:
            raise ValueError("Indica el instante como AAAA-MM-DD HH:MM (por ejemplo 2018-11-06 07:30).")
        return f"{m.group(1)} {int(m.group(2)):02d}:{m.group(3)}"

    def _horas(self, q):
        """Horizonte pedido en la pregunta ('4 horas', 'mañana' = 24 h); por defecto 1 h."""
        if "manana" in q or "dia siguiente" in q:
            return 24
        m = _HORAS.search(q)
        return int(m.group(1)) if m else 1

    def responder(self, pregunta: str) -> str:
        q = "".join(c for c in unicodedata.normalize("NFD", pregunta.lower())
                    if unicodedata.category(c) != "Mn")      # sin tildes
        t = self._instante(pregunta)
        try:
            return self._responder(q, t, self._horas(q))
        except ValueError as e:           # horizonte o instante inválido: se explica, no se cae
            return f"No puedo responder: {e}"

    def _responder(self, q, t, h):
        if any(w in q for w in ("alerta", "riesgo", "pico", "peligro")):
            r = self.s.generar_alerta(t, h)
            texto = f"[{r['nivel']}] {r['mensaje']}"
            if r["acciones"]:
                texto += " Acciones sugeridas: " + " ".join(f"({i}) {x}" for i, x in enumerate(r["acciones"], 1))
            return texto
        futuro = ("pronost", "esper", "habra", "sera", "consumir", "manana") 
        if any(w in q for w in ("kwh", "consumo", "consumir", "cuanto")) and (
                any(w in q for w in futuro) or _HORAS.search(q)):
            r = self.s.pronosticar_consumo(t, h)
            return (f"Consumo esperado a las {r['instante_objetivo'][11:16]} (en {h} h): "
                    f"{r['consumo_esperado_kWh']} kWh en ese intervalo de 15 min.")
        if any(w in q for w in ("carga", "nivel", "pronost", "esper")):
            r = self.s.pronosticar_carga(t, h)
            return (f"Carga esperada a las {r['instante_objetivo'][11:16]} (en {h} h): {r['carga_esperada']} "
                    f"(probabilidades {r['probabilidades']}).")
        r = self.s.consultar_estado(t)
        return (f"A las {r['instante']}: {r['consumo_kWh']} kWh, carga {r['carga_actual']}, "
                f"FP inductivo {r['factor_potencia_inductivo']}%, día {r['tipo_dia']}.")


def crear_agente_langchain(sistema: SistemaEnergia, llm):
    """Agente LangChain con las 4 herramientas. `llm` es cualquier chat model de LangChain
    (ChatAnthropic, ChatOpenAI, ChatOllama para un modelo local gratuito, etc.).

    Requiere:  pip install langchain langgraph   (+ el paquete del proveedor del LLM)
    """
    from langchain_core.tools import tool
    from langgraph.prebuilt import create_react_agent

    @tool
    def consultar_estado(instante: str) -> dict:
        """Estado observado (consumo, carga, factor de potencia) en 'AAAA-MM-DD HH:MM'."""
        return sistema.consultar_estado(instante)

    @tool
    def pronosticar_carga(instante: str, horas: int = 1) -> dict:
        """Nivel de carga (Light/Medium/Maximum_Load) esperado dentro de `horas` horas (1, 4 o 24) desde 'AAAA-MM-DD HH:MM'."""
        return sistema.pronosticar_carga(instante, horas)

    @tool
    def pronosticar_consumo(instante: str, horas: int = 1) -> dict:
        """Consumo en kWh esperado en el intervalo de 15 min que ocurre `horas` horas (1, 4 o 24) después de 'AAAA-MM-DD HH:MM'. NO es un total acumulado; informa también la hora objetivo."""
        return sistema.pronosticar_consumo(instante, horas)

    @tool
    def generar_alerta(instante: str, horas: int = 1) -> dict:
        """Alerta operativa (NORMAL/VIGILANCIA/ALERTA) por riesgo de carga máxima dentro de `horas` horas (1, 4 o 24); incluye las acciones preventivas sugeridas."""
        return sistema.generar_alerta(instante, horas)

    prompt = ("Eres un asistente de gestión energética de una acería (DAEWOO Steel). "
              "REGLAS: (1) Responde en español y usa SIEMPRE las herramientas para cualquier cifra; no inventes valores. "
              "(2) Los instantes se escriben 'AAAA-MM-DD HH:MM' (año 2018). "
              "(3) Si preguntan por el consumo o el estado en una hora concreta SIN pedir un pronóstico, "
              "usa consultar_estado (es un dato observado, no una predicción). "
              "(4) Usa las herramientas de pronóstico solo si preguntan por el futuro; el horizonte debe ser 1, 4 o 24 horas "
              "y si no lo indican usa 1. No cambies la hora que pidió el usuario. "
              "(5) Indica siempre la hora objetivo del pronóstico y aclara que el consumo en kWh corresponde "
              "a un intervalo de 15 minutos, no a un total acumulado. "
              "(6) Si la pregunta no se puede responder con las herramientas, dilo en lugar de inventar. "
              "(7) Si el usuario no indica la HORA exacta (solo el día), NO supongas una: pregúntale la hora "
              "en formato HH:MM antes de llamar a cualquier herramienta. "
              "(8) Si la alerta trae 'acciones', preséntalas tal cual; no agregues otras acciones propias.")
    return create_react_agent(llm, [consultar_estado, pronosticar_carga, pronosticar_consumo, generar_alerta],
                              prompt=prompt)
