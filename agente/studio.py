"""Punto de entrada para LangGraph Studio (langgraph dev).

LangGraph Studio gestiona su propia persistencia visual, por eso aquí compilamos el mismo
grafo de agente/grafo.py sin pasar checkpointer/store manuales.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agente.grafo import construir  # noqa: E402

grafo = construir().compile()
