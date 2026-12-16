"""Servidor principal y CLI de MaintenAgent.

Uso:
  python runner.py                Arranca el servidor web (GET / para reportantes, GET /admin para ingeniería)
                                  y la escucha en tiempo real de botones HITL en Slack (Socket Mode).
  python runner.py --probar-slack Verifica conexión con Slack y envía mensaje de prueba.
  python runner.py --probar-jira  Verifica conexión con el servidor MCP en línea de Atlassian.
  python runner.py --mermaid      Imprime el diagrama Mermaid del grafo generado desde el código.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agente import admision
from agente import gobernanza as gob
from agente.config import (
    ADMIN_TOKEN,
    CHAT_MODEL,
    JIRA_PROYECTO_PERMITIDO,
    PROYECTO_TRAZAS,
    PUERTO,
    TRAZAS,
    env_str,
)
from agente.grafo import (
    crear_grafo,
    exportar_mermaid,
    interrupcion_pendiente,
    procesar_reporte,
    resolver_aprobacion,
)
from agente.mcp_jira import probar_conexion_jira
from agente.slack_canal import detener_escucha_slack, iniciar_escucha_slack, probar_conexion_slack

estado_app: dict[str, Any] = {
    "grafo": None,
    "slack_escuchando": False,
}
candado_grafo = threading.Lock()

# Registro en memoria de los reportes procesados en esta sesión (sincroniza /, /admin y Slack)
REPORTES: dict[str, dict[str, Any]] = {}


def _verificar_admin(token_recibido: str | None) -> None:
    esperado = env_str("ADMIN_TOKEN", ADMIN_TOKEN)
    if esperado and (token_recibido or "").strip() != esperado:
        raise HTTPException(status_code=401, detail="Token de administrador inválido o faltante.")


def _resumen_publico_reporte(reg: dict[str, Any]) -> dict[str, Any]:
    """Devuelve únicamente el estatus mínimo para el reportante (sin IDs de Jira ni detalles internos)."""
    return {
        "seguimiento_key": reg["thread_id"],  # solo para sondeo interno del navegador; la UI no lo muestra
        "hora": reg["hora"],
        "titulo": (reg.get("reporte_normalizado") or {}).get("titulo", "Reporte de incidencia"),
        "estatus": reg["estatus"],
        "mensaje_publico": reg["mensaje_publico"],
    }


def _registrar_resultado_grafo(res: dict[str, Any]) -> dict[str, Any]:
    tid = res["thread_id"]
    hora = datetime.now().strftime("%H:%M:%S")
    clave_jira = ""
    if res.get("en_pausa_hitl"):
        estatus = "en_revision"
        mensaje_publico = "Recibimos tu reporte y está en revisión. Te avisaremos aquí cuando quede registrado."
        mensaje_interno = "Pausado en HITL (coincidencia incierta) esperando decisión de ingeniería."
    elif res.get("bloqueado_por"):
        estatus = "rechazado"
        mensaje_publico = "No se pudo registrar tu reporte."
        mensaje_interno = f"Bloqueado/descartado: {res.get('bloqueado_por')}"
    elif (res.get("resultado_jira") or {}).get("ok"):
        rj = res["resultado_jira"]
        clave_jira = str(rj.get("clave", ""))
        estatus = "registrado"
        mensaje_publico = "Tu reporte fue registrado correctamente. Gracias por avisarnos."
        if rj.get("accion") == "registrar_duplicado":
            orig = rj.get("ticket_original", "")
            mensaje_interno = f"Registrado como {clave_jira}, enlazado como duplicado de {orig} y cerrado como duplicado."
        else:
            mensaje_interno = f"Incidencia registrada en Jira con folio {clave_jira}."
    else:
        estatus = "error"
        mensaje_publico = "No se pudo registrar tu reporte en este momento. Intenta de nuevo más tarde."
        mensaje_interno = f"Error al registrar en Jira: {(res.get('resultado_jira') or {}).get('error', 'desconocido')}"

    registro = {
        "thread_id": tid,
        "hora": hora,
        "estatus": estatus,
        "mensaje_publico": mensaje_publico,
        "mensaje_seguimiento": mensaje_interno,
        "clave_jira": clave_jira,
        "en_pausa_hitl": bool(res.get("en_pausa_hitl")),
        "pausa": res.get("pausa"),
        "bloqueado_por": res.get("bloqueado_por"),
        "reporte_normalizado": res.get("reporte_normalizado"),
        "estado_similitud": res.get("estado_similitud"),
        "candidatos_duplicados": res.get("candidatos_duplicados", []),
        "propuesta": res.get("propuesta"),
        "resultado_jira": res.get("resultado_jira"),
        "bitacora": res.get("bitacora", []),
    }
    REPORTES[tid] = registro
    return registro


def _aplicar_decision_hitl(thread_id: str, accion: str, quien: str) -> str:
    """Callback unificado usado tanto por los botones de Slack como por el panel /admin."""
    with candado_grafo:
        res = resolver_aprobacion(estado_app["grafo"], thread_id, accion, quien=quien)

    rj = res.get("resultado_jira") or {}
    if rj.get("ok"):
        clave = rj.get("clave", "")
        estatus = "registrado"
        mensaje_publico = "Tu reporte fue registrado correctamente. Gracias por avisarnos."
        if accion == "confirmar_duplicado":
            orig = rj.get("ticket_original", "")
            msg = (
                f"Confirmado como duplicado por {quien}. Se creó {clave}, se vinculó como duplicado de "
                f"{orig} (el original permanece abierto) y se cerró {clave} como duplicado."
            )
        else:
            msg = f"Confirmado como incidencia nueva por {quien}. Ticket creado en Jira: {clave}."
    else:
        clave = ""
        estatus = "error"
        mensaje_publico = "No se pudo registrar tu reporte en este momento."
        msg = f"Decisión aplicada por {quien} ({accion}), pero ocurrió un error en Jira: {rj.get('error', 'desconocido')}."

    reg = REPORTES.get(thread_id)
    if reg:
        reg["en_pausa_hitl"] = False
        reg["pausa"] = None
        reg["estatus"] = estatus
        reg["clave_jira"] = clave
        reg["mensaje_publico"] = mensaje_publico
        reg["mensaje_seguimiento"] = msg
        reg["resultado_jira"] = rj
        reg["bitacora"] = res.get("bitacora", reg.get("bitacora", []))

    print(f"  >> HITL [{thread_id}] ({quien}) -> {accion.upper()} | {msg}")
    return msg


@asynccontextmanager
async def lifespan(app: FastAPI):
    estado_app["grafo"] = crear_grafo()
    estado_app["slack_escuchando"] = iniciar_escucha_slack(_aplicar_decision_hitl)

    print("=" * 64)
    print("  MaintenAgent - Agente de Triaje de Incidencias")
    print("=" * 64)
    print(f"  Modelo LLM:       {env_str('CHAT_MODEL', CHAT_MODEL)}")
    print(f"  Proyecto Jira:    {env_str('JIRA_PROYECTO_PERMITIDO', JIRA_PROYECTO_PERMITIDO)} (Atlassian Remote MCP)")
    print(f"  Slack SocketMode: {'activo (botones HITL escuchando)' if estado_app['slack_escuchando'] else 'inactivo / simulado'}")
    print(f"  LangSmith:        {'activo -> ' + PROYECTO_TRAZAS if TRAZAS else 'inactivo'}")
    g = gob.leer_estado()
    print("  Guardrails:       " + ", ".join(f"{k}={'ON' if g[k] else 'off'}" for k in gob.GUARDRAILS))
    if g.get("detenido"):
        print("  [KILL-SWITCH ACTIVO]")
    print(f"\n  Portal Reportantes:  http://127.0.0.1:{PUERTO}/")
    print(f"  Panel Ingenieria:    http://127.0.0.1:{PUERTO}/admin")
    print("  Presiona Ctrl+C para detener.\n")

    yield
    detener_escucha_slack()


app = FastAPI(title="MaintenAgent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="web"), name="static")


# ==================== Modelos HTTP ====================

class ChatEntrada(BaseModel):
    session_id: str = Field(..., min_length=2, max_length=80)
    mensaje: str = Field(default="", max_length=4000)


class DecisionEntrada(BaseModel):
    accion: str  # "confirmar_duplicado" o "crear_nuevo"
    quien: str = "Ingeniero (/admin)"


class GuardrailEntrada(BaseModel):
    guardrail: str
    valor: bool


# ==================== Rutas Públicas (Reportante) ====================

@app.get("/")
def vista_reportante():
    return FileResponse("web/index.html")


@app.post("/api/chat")
def chat_reportante(entrada: ChatEntrada):
    """Recibe un mensaje del reportante (Capa 1) y, SOLO si es viable, activa el Grafo (Capa 2)."""
    try:
        r_adm = admision.procesar_mensaje_reportante(entrada.session_id, entrada.mensaje)
    except Exception as e:
        print(f"  [Error admisión] {type(e).__name__}: {e}")
        return {
            "estado": "error",
            "mensaje_usuario": "No se pudo procesar tu mensaje en este momento. Intenta de nuevo más tarde.",
            "seguimiento": None,
        }

    estado_final = r_adm["estado"]
    mensaje_final = r_adm["mensaje_usuario"]
    seguimiento = None

    if r_adm["estado"] == "listo" and r_adm.get("reporte"):
        try:
            with candado_grafo:
                res_grafo = procesar_reporte(
                    estado_app["grafo"],
                    reporte_normalizado=r_adm["reporte"],
                    tags=["maintenagent", "web-reportante"],
                    metadata={"session_id": entrada.session_id, "origen": "web"},
                )
            reg = _registrar_resultado_grafo(res_grafo)
            seguimiento = _resumen_publico_reporte(reg)
            print(f"  >> Reporte [{reg['thread_id']}] -> estatus={reg['estatus']} | jira={reg['clave_jira'] or '-'}")
            admision.reiniciar_sesion(entrada.session_id)

            # Solo informamos si el reporte se realizó, quedó en revisión o no se pudo realizar (sin IDs ni info interna)
            if reg["estatus"] in ("registrado", "en_revision"):
                estado_final = "listo"
                mensaje_final = reg["mensaje_publico"]
            elif reg["estatus"] == "rechazado":
                estado_final = "bloqueado"
                mensaje_final = "No se pudo registrar tu reporte. Por favor describe únicamente el fallo técnico."
            else:
                estado_final = "error"
                mensaje_final = "No se pudo registrar tu reporte en este momento. Intenta de nuevo más tarde."
        except Exception as e:
            print(f"  [Error grafo] {type(e).__name__}: {e}")
            return {
                "estado": "error",
                "mensaje_usuario": "No se pudo registrar tu reporte en este momento. Intenta de nuevo más tarde.",
                "seguimiento": None,
            }

    return {
        "estado": estado_final,
        "mensaje_usuario": mensaje_final,
        "seguimiento": seguimiento,
    }


@app.post("/api/chat/nuevo")
def nueva_conversacion(entrada: ChatEntrada):
    admision.reiniciar_sesion(entrada.session_id)
    return {"ok": True}


@app.get("/api/reporte/{thread_id}")
def estado_reporte_publico(thread_id: str):
    reg = REPORTES.get(thread_id)
    if not reg:
        raise HTTPException(status_code=404, detail="Reporte no encontrado.")
    return _resumen_publico_reporte(reg)


# ==================== Rutas de Ingeniería (/admin) ====================

@app.get("/admin")
def vista_admin():
    return FileResponse("web/admin.html")


@app.get("/api/admin/estado")
def admin_estado(x_admin_token: str | None = Header(default=None)):
    _verificar_admin(x_admin_token)
    pendientes = []
    for tid, reg in REPORTES.items():
        if reg.get("en_pausa_hitl"):
            pausa = interrupcion_pendiente(estado_app["grafo"], tid)
            if pausa:
                pendientes.append({"thread_id": tid, "hora": reg["hora"], "pausa": pausa})
    return {
        "modelo": env_str("CHAT_MODEL", CHAT_MODEL),
        "proyecto_jira": env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO),
        "slack_socket_mode": estado_app["slack_escuchando"],
        "langsmith_proyecto": PROYECTO_TRAZAS if TRAZAS else None,
        "gobernanza": gob.leer_estado(),
        "nombres_guardrails": gob.GUARDRAILS,
        "conteo_bloqueos": gob.contar_bloqueos(),
        "pendientes_hitl": pendientes,
        "reportes": list(reversed(list(REPORTES.values())))[:25],
        "auditoria": gob.leer_auditoria(limite=50),
    }


@app.post("/api/admin/aprobaciones/{thread_id}")
def admin_decidir(thread_id: str, d: DecisionEntrada, x_admin_token: str | None = Header(default=None)):
    _verificar_admin(x_admin_token)
    if d.accion not in ("confirmar_duplicado", "crear_nuevo"):
        raise HTTPException(status_code=400, detail="Acción inválida: usa 'confirmar_duplicado' o 'crear_nuevo'.")
    try:
        msg = _aplicar_decision_hitl(thread_id, d.accion, d.quien)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"ok": True, "mensaje": msg}


@app.post("/api/admin/guardrails")
def admin_guardrail(g: GuardrailEntrada, x_admin_token: str | None = Header(default=None)):
    _verificar_admin(x_admin_token)
    if g.guardrail not in gob.GUARDRAILS:
        raise HTTPException(status_code=400, detail="Guardrail no válido.")
    nuevo = gob.guardar_estado({g.guardrail: g.valor})
    gob.auditar("Ingeniería (/admin)", "cambio", g.guardrail, f"{g.guardrail} -> {'ON' if g.valor else 'off'}")
    print(f"  >> Guardrail {g.guardrail}: {'ON' if g.valor else 'off'}")
    return nuevo


@app.post("/api/admin/kill/{accion}")
def admin_kill(accion: str, x_admin_token: str | None = Header(default=None)):
    _verificar_admin(x_admin_token)
    if accion == "alto":
        return {"mensaje": gob.activar_kill_switch("Ingeniería (/admin)")}
    if accion == "reanudar":
        return {"mensaje": gob.reanudar("Ingeniería (/admin)")}
    raise HTTPException(status_code=400, detail="Acción no válida.")


@app.get("/api/admin/mermaid")
def admin_mermaid(x_admin_token: str | None = Header(default=None)):
    _verificar_admin(x_admin_token)
    return {"mermaid": exportar_mermaid(estado_app["grafo"])}


#Punto de entrada CLI

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MaintenAgent - Agente de triaje de incidencias")
    parser.add_argument("--probar-slack", action="store_true", help="Verifica conexión con Slack y envía prueba")
    parser.add_argument("--probar-jira", action="store_true", help="Verifica conexión con Jira vía Atlassian MCP")
    parser.add_argument("--mermaid", action="store_true", help="Imprime el diagrama Mermaid del grafo")
    args = parser.parse_args()

    if args.probar_slack:
        print(json.dumps(probar_conexion_slack(enviar_mensaje=True), ensure_ascii=False, indent=2))
        sys.exit(0)
    if args.probar_jira:
        print(json.dumps(probar_conexion_jira(), ensure_ascii=False, indent=2))
        sys.exit(0)
    if args.mermaid:
        g = crear_grafo()
        print(exportar_mermaid(g))
        sys.exit(0)

    uvicorn.run(app, host="127.0.0.1", port=PUERTO, log_level="warning")
