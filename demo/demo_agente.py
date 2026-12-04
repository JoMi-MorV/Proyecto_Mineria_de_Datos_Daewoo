"""Chat por consola con el agente de gestión energética.

Uso (desde la raíz del repo, con el venv activado):
    python demo/demo_agente.py                      # modo de reglas (sin internet ni API key)
    python demo/demo_agente.py --modo ollama        # LangChain + modelo local (Ollama)
    python demo/demo_agente.py --modo ollama --modelo qwen2.5:7b
    python demo/demo_agente.py --modo ollama --pasos     # ver qué herramientas llama el modelo

Escribe 'salir' para terminar. Los instantes van como AAAA-MM-DD HH:MM (año 2018).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from proyecto_final.agente import AgenteReglas, SistemaEnergia, crear_agente_langchain  # noqa: E402

EJEMPLOS = [
    "¿Cómo está la planta a las 2018-10-02 09:45?",
    "Son las 2018-10-02 09:45. ¿Hay riesgo de pico de carga en la próxima hora?",
    "Son las 2018-10-02 09:45. ¿Cuánto consumirá la planta dentro de 4 horas?",
    "Son las 2018-10-02 09:45. ¿Qué carga habrá dentro de 24 horas?",
    "Son las 2018-11-11 03:00 (domingo). ¿Hay riesgo de pico de carga en la próxima hora?",
]


def mostrar_pasos(mensajes):
    """Imprime qué herramientas llamó el modelo, con qué argumentos y qué devolvieron."""
    print("  --- pasos del agente ---")
    for m in mensajes:
        if m.type == "human":
            print(f"  [pregunta] {m.content}")
        elif m.type == "ai":
            for c in getattr(m, "tool_calls", None) or []:
                print(f"  [el modelo llama] {c['name']}({c['args']})")
        elif m.type == "tool":
            print(f"  [la herramienta devuelve] {m.content}")
    print("  ------------------------")


def construir_responder(modo, modelo, sistema, pasos=False):
    if modo == "reglas":
        return AgenteReglas(sistema).responder
    from langchain_ollama import ChatOllama               # pip install langchain-ollama
    agente = crear_agente_langchain(sistema, ChatOllama(model=modelo, temperature=0))

    def responder(pregunta):
        r = agente.invoke({"messages": [("user", pregunta)]})
        if pasos:
            mostrar_pasos(r["messages"])
        return r["messages"][-1].content
    return responder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=["reglas", "ollama"], default="reglas")
    ap.add_argument("--modelo", default="llama3.1", help="modelo de Ollama (modo ollama)")
    ap.add_argument("--pasos", action="store_true",
                    help="muestra qué herramientas llama el modelo, con qué argumentos y qué devuelven")
    a = ap.parse_args()
    print("Entrenando modelos (≈20 s la primera vez)...")
    sistema = SistemaEnergia()
    responder = construir_responder(a.modo, a.modelo, sistema, a.pasos)
    print(f"\nAgente listo (modo {a.modo}). Ejemplos:")
    for e in EJEMPLOS:
        print("  -", e)
    print("Escribe 'salir' para terminar.\n")
    while True:
        try:
            q = input("Gerente> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"salir", "exit", "quit"}:
            break
        if not q:
            continue
        try:
            print("Agente>", responder(q), "\n")
        except Exception as e:                            # la demo no debe caerse
            print("Agente> No pude responder:", e, "\n")


if __name__ == "__main__":
    main()
