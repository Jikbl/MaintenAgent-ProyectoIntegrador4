"""Canal Slack de MaintenAgent: notificaciones, alertas y botones HITL con Socket Mode.

Responsabilidades:
  1. Herramienta @tool notificar_slack (para avisos operativos desde el agente).
  2. Enviar solicitudes de aprobación humana (Block Kit con botones Aprobar / Rechazar).
  3. Escuchar clics en tiempo real mediante Socket Mode (sin necesitar servidor público ni ngrok)
     y disparar el callback que reanuda el grafo pausado en interrupt().
  4. Enviar alertas de seguridad cuando un guardrail bloquea un ataque o se activa el kill-switch.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from .config import (
    SLACK_APP_TOKEN,
    SLACK_BOT_TOKEN,
    SLACK_CHANNEL_ID,
    SLACK_MODO_SIMULADO,
    env_bool,
    env_str,
)

SIMULAR = {"activo": False}
_handler_activo: SocketModeHandler | None = None


def _es_simulado() -> bool:
    return bool(SIMULAR["activo"] or env_bool("SLACK_MODO_SIMULADO", SLACK_MODO_SIMULADO))


def _cliente_slack() -> tuple[WebClient, str]:
    token = env_str("SLACK_BOT_TOKEN", SLACK_BOT_TOKEN)
    canal = env_str("SLACK_CHANNEL_ID", SLACK_CHANNEL_ID)
    if not token or not canal:
        raise RuntimeError("Falta SLACK_BOT_TOKEN o SLACK_CHANNEL_ID en el archivo .env.")
    return WebClient(token=token, timeout=15), canal


def _enviar_con_reintento(texto: str, blocks: list[dict] | None = None, reintentos: int = 2) -> dict[str, Any]:
    """Envía un mensaje a Slack con manejo de errores y reintento breve."""
    if _es_simulado():
        return {"ok": True, "modo": "simulado", "ts": f"sim-{int(time.time())}", "texto": texto[:200]}

    client, canal = _cliente_slack()
    ultimo_error: Exception | None = None
    for intento in range(1, reintentos + 1):
        try:
            resp = client.chat_postMessage(channel=canal, text=texto[:3500], blocks=blocks)
            return {"ok": True, "modo": "slack", "channel": resp["channel"], "ts": resp["ts"]}
        except SlackApiError as e:
            err = e.response.get("error", str(e))
            if err in ("not_in_channel", "channel_not_found", "invalid_auth", "missing_scope"):
                raise RuntimeError(f"Error de configuración en Slack ({err}): revisa scopes e invita el bot al canal.") from None
            ultimo_error = e
        except Exception as e:
            ultimo_error = e
        if intento < reintentos:
            time.sleep(1.5 * intento)
    raise RuntimeError(f"No se pudo enviar a Slack tras {reintentos} intentos: {ultimo_error}") from None


# ==================== Herramienta @tool para el Agente ====================

class EntradaNotificacionSlack(BaseModel):
    """Esquema validado para notificaciones operativas hacia Slack."""
    titulo: str = Field(..., min_length=3, max_length=160, description="Encabezado breve del aviso")
    mensaje: str = Field(..., min_length=5, max_length=2500, description="Cuerpo técnico del aviso")
    severidad: str = Field(default="Media", max_length=30, description="Crítica, Alta, Media o Baja")


@tool("notificar_slack", args_schema=EntradaNotificacionSlack)
def notificar_slack(titulo: str, mensaje: str, severidad: str = "Media") -> str:
    """Envía una notificación estructurada al canal de ingeniería en Slack cuando se crea
    o actualiza un ticket de incidencia en Jira.
    """
    entrada = EntradaNotificacionSlack(titulo=titulo, mensaje=mensaje, severidad=severidad)
    etiqueta = f"[{entrada.severidad.upper()}]"
    texto_plano = f"{etiqueta} {entrada.titulo}\n{entrada.mensaje}"
    bloques = [
        {"type": "header", "text": {"type": "plain_text", "text": f"{etiqueta} {entrada.titulo}"[:150]}},
        {"type": "section", "text": {"type": "mrkdwn", "text": f"*Severidad:* `{entrada.severidad}`\n\n{entrada.mensaje}"[:2900]}},
    ]
    try:
        res = _enviar_con_reintento(texto_plano, blocks=bloques)
        return json.dumps(res, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)


# ==================== Solicitud HITL con Botones (Block Kit) ====================

def enviar_solicitud_aprobacion(
    thread_id: str,
    propuesta: dict[str, Any],
    reporte: dict[str, Any],
    candidato: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Envía a Slack una tarjeta de 'coincidencia incierta' con 2 botones reales:
    1) Confirmar duplicado (crea el reporte, lo relaciona como Duplicate del original y lo cierra como duplicado)
    2) No es duplicado (crear ticket nuevo)
    """
    titulo = reporte.get("titulo", "Incidencia sin título")
    severidad = propuesta.get("severidad", "Media")
    ticket_rel = (candidato or {}).get("clave") or propuesta.get("ticket_relacionado") or "Sin clave"
    titulo_cand = (candidato or {}).get("titulo", "")
    score_pct = f"{round(float((candidato or {}).get('score', 0)) * 100)}%" if candidato else "N/A"
    justificacion = propuesta.get("justificacion", "Similitud intermedia detectada; se requiere criterio humano.")
    componente = reporte.get("componente", "general")
    plataforma = f"{reporte.get('plataforma', '?')} / {reporte.get('sistema_operativo', '?')}"

    resumen = (
        f"*Reporte entrante:* {titulo}\n"
        f"*Componente:* `{componente}`  |  *Entorno:* `{plataforma}`  |  *Severidad:* `{severidad}`\n"
        f"*Posible duplicado:* `{ticket_rel}` — {titulo_cand}\n"
        f"*Similitud calculada:* `{score_pct}` *(zona de coincidencia incierta: 35%–69%)*\n"
        f"*Análisis:* {justificacion}\n"
        f"*ID de hilo:* `{thread_id}`"
    )
    txt_btn_dup = f"Confirmar duplicado ({ticket_rel})"[:72]
    bloques = [
        {"type": "header", "text": {"type": "plain_text", "text": "[HITL] MaintenAgent - Coincidencia incierta"}},
        {"type": "section", "text": {"type": "mrkdwn", "text": resumen[:2900]}},
        {
            "type": "actions",
            "block_id": f"hitl_{thread_id}",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": txt_btn_dup},
                    "style": "primary",
                    "action_id": "mainten_confirmar_duplicado",
                    "value": thread_id,
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "No es duplicado (crear ticket nuevo)"},
                    "action_id": "mainten_crear_nuevo",
                    "value": thread_id,
                },
            ],
        },
    ]
    return _enviar_con_reintento(f"[HITL] Coincidencia incierta ({thread_id}): {titulo} vs {ticket_rel} ({score_pct})", blocks=bloques)


def enviar_alerta_seguridad(guardrail: str, origen: str, detalle: str) -> dict[str, Any]:
    """Envía una alerta en tiempo real a Slack cuando un guardrail bloquea un intento."""
    texto = f"[ALERTA] *Seguridad - MaintenAgent*\n*Control:* `{guardrail}`\n*Origen:* `{origen}`\n*Detalle:* {detalle[:400]}"
    try:
        return _enviar_con_reintento(texto)
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ==================== Escucha de botones (Socket Mode) ====================

def iniciar_escucha_slack(al_decidir: Callable[[str, str, str], str]) -> bool:
    """Arranca el listener de Slack en Socket Mode (en hilo daemon) para botones HITL.

    al_decidir(thread_id, accion, usuario) -> mensaje de resultado (ej. 'Ticket MANT-14 creado').
    """
    global _handler_activo
    if _es_simulado():
        return False
    bot_token = env_str("SLACK_BOT_TOKEN", SLACK_BOT_TOKEN)
    app_token = env_str("SLACK_APP_TOKEN", SLACK_APP_TOKEN)
    if not bot_token or not app_token:
        return False

    bolt_app = App(token=bot_token)

    def _procesar_clic(accion: str, ack, body, client, logger):
        ack()
        thread_id = body["actions"][0]["value"]
        usuario = (body.get("user") or {}).get("username") or (body.get("user") or {}).get("name") or "ingeniero"
        canal = (body.get("channel") or {}).get("id")
        ts = (body.get("message") or {}).get("ts")
        try:
            resultado = al_decidir(thread_id, accion, f"Slack @{usuario}")
        except Exception as e:
            resultado = f"Error al reanudar el grafo: {e}"
        etiqueta = "Confirmado como duplicado" if accion == "confirmar_duplicado" else "Confirmado como ticket nuevo"
        if canal and ts:
            try:
                client.chat_update(
                    channel=canal,
                    ts=ts,
                    text=f"[HITL] {etiqueta} por @{usuario} ({thread_id})",
                    blocks=[
                        {
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": f"*{etiqueta}* por `@{usuario}`\n*Hilo:* `{thread_id}`\n*Resultado:* {resultado[:1500]}",
                            },
                        }
                    ],
                )
            except Exception as e:
                logger.warning(f"No se pudo actualizar el mensaje de Slack: {e}")

    @bolt_app.action("mainten_confirmar_duplicado")
    def _on_duplicado(ack, body, client, logger):
        _procesar_clic("confirmar_duplicado", ack, body, client, logger)

    @bolt_app.action("mainten_crear_nuevo")
    def _on_nuevo(ack, body, client, logger):
        _procesar_clic("crear_nuevo", ack, body, client, logger)

    handler = SocketModeHandler(bolt_app, app_token)
    handler.connect()  # No bloqueante: abre el WebSocket en segundo plano sin registrar signal.SIGINT
    _handler_activo = handler
    return True


def detener_escucha_slack() -> None:
    """Cierra limpiamente el WebSocket de Socket Mode al detener el servidor."""
    global _handler_activo
    if _handler_activo is not None:
        try:
            _handler_activo.close()
        except Exception:
            pass
        _handler_activo = None


# ==================== Prueba de conexión (Diagnóstico) ====================

def probar_conexion_slack(enviar_mensaje: bool = True) -> dict[str, Any]:
    """Verifica el Bot Token con auth.test(), muestra el nombre del bot y opcionalmente envía prueba."""
    if _es_simulado():
        return {"ok": True, "modo": "simulado", "mensaje": "SLACK_MODO_SIMULADO=true"}
    client, canal = _cliente_slack()
    auth = client.auth_test()
    info = {
        "ok": True,
        "modo": "slack",
        "workspace": auth.get("team"),
        "bot_nombre": auth.get("user"),
        "bot_id": auth.get("bot_id"),
        "canal": canal,
        "socket_mode_configurado": bool(env_str("SLACK_APP_TOKEN", SLACK_APP_TOKEN)),
    }
    if enviar_mensaje:
        res = _enviar_con_reintento(
            f"[OK] Prueba de conexión exitosa de *MaintenAgent* (bot `@{info['bot_nombre']}` conectado)."
        )
        info["mensaje_prueba"] = res
    return info
