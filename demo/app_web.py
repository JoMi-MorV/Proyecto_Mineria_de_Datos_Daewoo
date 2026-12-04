"""Interfaz web mínima del agente (Gradio). Opcional: solo para la demostración.

    pip install gradio
    python demo/app_web.py                  # modo de reglas
    python demo/app_web.py --modo ollama    # LangChain + Ollama
Abre la dirección que imprime (normalmente http://127.0.0.1:7860).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_agente import EJEMPLOS, SistemaEnergia, construir_responder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["reglas", "ollama"], default="reglas")
    ap.add_argument("--modelo", default="llama3.1")
    a = ap.parse_args()
    import gradio as gr
    responder = construir_responder(a.modo, a.modelo, SistemaEnergia(), pasos=False)

    def chat(mensaje, historial):
        try:
            return responder(mensaje)
        except Exception as e:
            return f"No pude responder: {e}"

    gr.ChatInterface(chat, examples=EJEMPLOS,
                     title="Asistente energético — DAEWOO Steel",
                     description=f"Modo: {a.modo}. Instantes en formato AAAA-MM-DD HH:MM (2018). "
                                 "Horizontes: 1, 4 o 24 horas.").launch()


if __name__ == "__main__":
    main()
