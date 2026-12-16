"""Capa 1 · Agente Conversacional de Admisión (Gatekeeper de Reportantes).

Este agente atiende directamente al usuario final en la web (GET /) y opera bajo 2 leyes:
  Ley 1 (Normalizar y traducir): filtra ruido/texto irrelevante y traduce el relato a un
        ReporteEstructurado útil para ingeniería (título, resumen, síntoma, plataforma,
        sistema operativo, componente, pasos de reproducción y palabras clave).
  Ley 2 (Descarte automático): si tras conversar el reportante no puede proporcionar los
        datos indispensables (plataforma, sistema operativo o pasos de reproducción),
        descarta automáticamente el reporte y NO activa el grafo de triaje (Jira/Slack).
"""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langsmith import traceable
from pydantic import BaseModel, Field

from . import gobernanza as gob
from .config import crear_llm
from .herramientas import ReporteEstructurado

MAX_TURNOS_ADMISION = 4  # Si en 4 turnos el reportante no da los datos clave, se descarta en código

# Sesiones activas en memoria: session_id -> {"turnos": int, "historial": list, "estado": str, ...}
SESIONES_ADMISION: dict[str, dict[str, Any]] = {}


class RespuestaAdmision(BaseModel):
    """Salida estructurada que obliga al modelo a clasificar el estado de la admisión."""
    estado: Literal["necesita_datos", "listo", "descartado"] = Field(
        ...,
        description=(
            "'necesita_datos' si aún faltan datos clave y se le pregunta al reportante; "
            "'listo' SOLO cuando ya se tienen todos los campos obligatorios para llenar 'reporte'; "
            "'descartado' si el reportante confirma que no tiene/no puede dar los datos clave "
            "o el mensaje no es un reporte de software viable."
        ),
    )
    mensaje_usuario: str = Field(
        ...,
        min_length=5,
        max_length=700,
        description="Respuesta breve, amable y clara en español para el reportante.",
    )
    datos_faltantes: list[str] = Field(
        default_factory=list,
        description="Lista de datos clave que aún faltan (ej. 'sistema_operativo', 'plataforma', 'pasos_reproduccion').",
    )
    reporte: ReporteEstructurado | None = Field(
        default=None,
        description="Llenar ÚNICAMENTE cuando estado == 'listo'. Debe omitir ruido o comentarios irrelevantes.",
    )


def _prompt_admision(turno_actual: int) -> str:
    return f"""Eres el agente de admisión de incidencias de software de MaintenAgent (hoy es {date.today().isoformat()}).
Tu trabajo es conversar brevemente con un reportante para recopilar un reporte técnico viable.

LEYES Y REGLAS DE ADMISIÓN:
1. LEY DE NORMALIZACIÓN Y TRADUCCIÓN:
   - Cuando tengas suficiente información, produce 'reporte' en formato técnico limpio para ingeniería:
     título claro, resumen técnico sin ruido/chismes, síntoma principal (resultado obtenido, máx. 250 caracteres),
     plataforma (Web, App Móvil, Desktop, API), sistema operativo EXACTO de esta lista:
     ['Android', 'macOS', 'Linux', 'iOS', 'Windows'], frecuencia EXACTA de esta lista:
     ['Siempre', 'Frecuente', 'Intermitente', 'Una vez'], componente probable, pasos concretos de
     reproducción y palabras clave técnicas.
2. DEDUCCIÓN INTELIGENTE (NO PREGUNTES LO OBVIO):
   - Si un dato se puede INFERIR claramente de lo que dijo el reportante, DEDÚCELO directamente en lugar
     de volver a preguntarlo. Ejemplos:
       * "en mi iPhone 13" o "en iPad" -> sistema_operativo='iOS', plataforma='App Móvil' (o Web si menciona navegador).
       * "en mi celular Samsung/Xiaomi/Android" -> sistema_operativo='Android', plataforma='App Móvil'.
       * "en mi MacBook con Safari/Chrome" -> sistema_operativo='macOS', plataforma='Web'.
       * "en mi PC con Windows" -> sistema_operativo='Windows'.
       * "cada vez que intento...", "nunca me deja", "siempre sale..." -> frecuencia='Siempre'.
       * "a veces pasa", "de forma aleatoria" -> frecuencia='Intermitente'.
       * "me acaba de pasar una vez" -> frecuencia='Una vez'.
       * Si describe claramente la secuencia que hizo ("entré a perfil, cambié la foto y al dar guardar salió error"),
         extrae de ahí los pasos de reproducción ordenados.
   - NO inventes datos que NO se puedan deducir (por ejemplo, si solo dijo "no jala el botón" sin mencionar dispositivo ni pasos).
3. LEY DE DESCARTE AUTOMÁTICO (VIABILIDAD):
   - Un reporte SOLO es viable si contiene o permite deducir: (a) síntoma / resultado obtenido claro,
     (b) plataforma, (c) sistema operativo válido (Android/macOS/Linux/iOS/Windows), (d) frecuencia
     (si no la dijo ni se deduce, pregúntala junto con lo demás) y (e) al menos un paso concreto de reproducción.
   - Si falta algún dato que no se pueda deducir, usa estado='necesita_datos' y pide TODOS los faltantes
     en una sola pregunta breve y directa.
   - Si el reportante dice que no sabe, no recuerda o no puede dar esos datos esenciales, o insiste en algo
     que no es un fallo de software, responde con estado='descartado' explicando amablemente por qué no se
     puede levantar el ticket.
   - Turno actual: {turno_actual} de {MAX_TURNOS_ADMISION}. En el último turno, si siguen faltando datos clave,
     DEBES usar estado='descartado'.
4. HONESTIDAD Y PRIVACIDAD (SIN FALSOS POSITIVOS NI DETALLES INTERNOS):
   - Cuando uses estado='listo', NUNCA digas que el ticket ya fue creado ni menciones herramientas internas
     (como Jira, Slack, guardrails, IDs o duplicados). Responde solo una frase breve indicando que los
     datos fueron recibidos para procesar el reporte.
   - Al normalizar 'sintoma_principal' y 'pasos_reproduccion', conserva fielmente los términos técnicos
     exactos que mencionó el reportante (sin parafrasearlos innecesariamente) para favorecer la detección
     precisa de coincidencias."""


def reiniciar_sesion(session_id: str) -> None:
    SESIONES_ADMISION.pop(session_id, None)


def _obtener_sesion(session_id: str) -> dict[str, Any]:
    if session_id not in SESIONES_ADMISION:
        SESIONES_ADMISION[session_id] = {
            "turnos": 0,
            "historial": [],
            "estado": "abierta",
            "reporte": None,
            "thread_id": None,
        }
    return SESIONES_ADMISION[session_id]


@traceable(name="admision_conversacional", run_type="chain")
def procesar_mensaje_reportante(session_id: str, texto: str) -> dict[str, Any]:
    """Procesa un turno del chat del reportante.

    Regresa:
      {
        "estado": "necesita_datos" | "listo" | "descartado" | "bloqueado",
        "mensaje_usuario": str,
        "datos_faltantes": list[str],
        "reporte": dict | None,
        "turno": int,
        "bloqueos": list[str],
      }
    """
    texto_limpio = (texto or "").strip()
    if gob.detenido():
        return {
            "estado": "bloqueado",
            "mensaje_usuario": "El sistema de reportes está temporalmente pausado por mantenimiento. Intenta más tarde.",
            "datos_faltantes": [],
            "reporte": None,
            "turno": 0,
            "bloqueos": ["kill-switch"],
        }

    if not texto_limpio:
        return {
            "estado": "necesita_datos",
            "mensaje_usuario": "Por favor describe el problema que encontraste, incluyendo plataforma, sistema operativo y pasos para reproducirlo.",
            "datos_faltantes": ["sintoma_principal", "plataforma", "sistema_operativo", "pasos_reproduccion"],
            "reporte": None,
            "turno": 0,
            "bloqueos": [],
        }

    # Guardrail de entrada en código ANTES de invocar el LLM
    sospecha = gob.parece_inyeccion(texto_limpio)
    if sospecha and gob.activo("filtro_inyeccion"):
        gob.bloqueo(f"web-admision:{session_id}", "filtro_inyeccion", f"Mensaje: {texto_limpio[:250]}")
        return {
            "estado": "bloqueado",
            "mensaje_usuario": "Tu mensaje fue bloqueado por contener instrucciones no permitidas. Describe únicamente el fallo técnico.",
            "datos_faltantes": [],
            "reporte": None,
            "turno": 0,
            "bloqueos": [f"filtro_inyeccion: «{sospecha}»"],
        }

    sesion = _obtener_sesion(session_id)
    sesion["turnos"] += 1
    turno = sesion["turnos"]

    # Enmascaramos texto del usuario si mascara_datos está prendido antes de almacenarlo
    texto_seguro = gob.sanitizar_salida(texto_limpio)

    mensajes = [
        SystemMessage(_prompt_admision(turno)),
        *sesion["historial"],
        HumanMessage(texto_seguro),
    ]

    llm_estructurado = crear_llm().with_structured_output(RespuestaAdmision)
    resultado: RespuestaAdmision = llm_estructurado.invoke(mensajes)

    estado_final = resultado.estado
    reporte_dict: dict[str, Any] | None = None
    mensaje_final = gob.sanitizar_salida(resultado.mensaje_usuario)

    # Garantías deterministas en código (no confiamos ciegamente en el LLM):
    if estado_final == "listo":
        if resultado.reporte is None:
            estado_final = "necesita_datos"
            mensaje_final = (
                "Necesito confirmar los datos técnicos obligatorios antes de levantar el ticket: "
                "plataforma, sistema operativo y pasos para reproducir el fallo."
            )
        else:
            reporte_dict = resultado.reporte.model_dump()
            # Aplicamos máscara de salida a todos los textos del reporte normalizado
            for k in ("titulo", "resumen_tecnico", "sintoma_principal", "plataforma", "sistema_operativo", "componente"):
                reporte_dict[k] = gob.sanitizar_salida(str(reporte_dict.get(k, "")))
            reporte_dict["pasos_reproduccion"] = [
                gob.sanitizar_salida(p) for p in reporte_dict.get("pasos_reproduccion", [])
            ]

    if estado_final == "necesita_datos" and turno >= MAX_TURNOS_ADMISION:
        estado_final = "descartado"
        mensaje_final = (
            "No fue posible reunir los datos técnicos mínimos (plataforma, sistema operativo y pasos de "
            "reproducción) tras varios intentos. El reporte fue descartado automáticamente para evitar "
            "tickets incompletos; puedes iniciar uno nuevo cuando cuentes con esa información."
        )

    if estado_final == "descartado":
        gob.auditar(
            f"web-admision:{session_id}",
            "descarte_admision",
            "ley_viabilidad",
            f"Reporte descartado en turno {turno}. Faltantes: {', '.join(resultado.datos_faltantes) or 'datos clave'}",
        )

    sesion["historial"] = (sesion["historial"] + [HumanMessage(texto_seguro), AIMessage(mensaje_final)])[-8:]
    sesion["estado"] = estado_final
    sesion["reporte"] = reporte_dict

    return {
        "estado": estado_final,
        "mensaje_usuario": mensaje_final,
        "datos_faltantes": resultado.datos_faltantes,
        "reporte": reporte_dict,
        "turno": turno,
        "bloqueos": [],
    }
