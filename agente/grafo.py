"""Capa 2 · Grafo de Triaje y Operación de MaintenAgent (LangGraph).

Flujo del grafo:

    START
      ↓
    validar_entrada ──(bloqueado)──────────────────────► registrar_rechazo ─► END
      ↓ (válido)
    normalizar_reporte ──(incompleto/descartado)───────► registrar_rechazo ─► END
      ↓ (estructurado)
    diagnosticar_y_buscar ◄──► herramientas_vigiladas (GuardedToolNode: Jira MCP + Similitud)
      ↓ (diagnóstico listo)
    clasificar_y_proponer
      ├──(coincidencia_incierta: 0.35–0.69)────────► aprobacion_humana (Slack + interrupt())
      │                                                  │ (confirmar_duplicado | crear_nuevo)
      │                                                  ▼
      └──(nuevo <0.35 o duplicado_seguro >=0.70)───► ejecutar_en_jira ─► END

Memoria de dos niveles:
  - Corto plazo (SqliteSaver -> datos/memoria.sqlite): checkpoint por thread_id; permite pausar
    con interrupt() y sobrevivir reinicios del servidor.
  - Largo plazo (SqliteStore -> datos/memoria_largo_plazo.sqlite): historial de incidencias
    normalizadas por componente para detectar recurrencias entre sesiones.
"""
from __future__ import annotations

import json
import operator
import os
import sqlite3
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from . import gobernanza as gob
from .config import DATOS, JIRA_PROYECTO_PERMITIDO, crear_llm, env_str
from .herramientas import ReporteEstructurado, calcular_similitud_incidencias
from .mcp_jira import buscar_incidencias_jira, crear_o_actualizar_ticket_jira
from .slack_canal import enviar_solicitud_aprobacion, notificar_slack

HERRAMIENTAS_DIAGNOSTICO = [buscar_incidencias_jira, calcular_similitud_incidencias]
HERRAMIENTAS_EJECUCION = [crear_o_actualizar_ticket_jira, notificar_slack]


# Esquema de Estado

class Estado(TypedDict, total=False):
    """Estado compartido del grafo (guarda solo lo estrictamente necesario)."""
    thread_id: str
    reporte_raw: str
    reporte_normalizado: dict[str, Any] | None
    bloqueado_por: str | None
    claves_jira_activas: list[str]
    candidatos_duplicados: list[dict[str, Any]]
    estado_similitud: str
    propuesta: dict[str, Any] | None
    requiere_aprobacion: bool
    decision_humana: dict[str, Any] | None
    resultado_jira: dict[str, Any] | None
    llamadas_tools: int
    messages: Annotated[list, add_messages]
    bitacora: Annotated[list[str], operator.add]


# Memoria de Largo Plazo (SqliteStore)

def leer_memoria_componente(store: BaseStore | None, componente: str) -> list[dict[str, Any]]:
    """Recupera incidencias históricas del mismo componente desde el SqliteStore."""
    if store is None:
        return []
    comp = (componente or "general").strip().lower()
    items = store.search(("componentes", comp), limit=10)
    return [it.value for it in items if isinstance(it.value, dict)]


def guardar_en_memoria(store: BaseStore | None, reporte: dict[str, Any], clave_jira: str, severidad: str) -> None:
    """Almacena la incidencia resuelta en memoria de largo plazo para futuras búsquedas."""
    if store is None:
        return
    comp = (reporte.get("componente") or "general").strip().lower()
    clave = clave_jira or f"LOCAL-{uuid.uuid4().hex[:6].upper()}"
    registro = {
        "clave": clave,
        "titulo": gob.sanitizar_salida(reporte.get("titulo", "")),
        "sintoma": gob.sanitizar_salida(reporte.get("sintoma_principal", "")),
        "componente": comp,
        "severidad": severidad,
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    store.put(("componentes", comp), clave, registro)


# ==================== 3. Modelos estructurados para nodos LLM ====================

class PropuestaTriaje(BaseModel):
    """Clasificación y acción propuesta sobre Jira tras el diagnóstico (usa el catálogo oficial de Jira)."""
    tipo_issue: Literal["Error"] = Field(default="Error", description="Todos los reportes de incidencias se registran como 'Error' en Jira.")
    severidad: Literal["Bloqueante", "Mayor", "Menor", "Trivial"] = Field(
        default="Menor",
        description="Severidad oficial de Jira: Bloqueante, Mayor, Menor o Trivial.",
    )
    urgencia: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Urgencia numérica (1=mínima, 2=baja, 3=media, 4=alta, 5=crítica/inmediata).",
    )
    accion: Literal["crear", "registrar_duplicado"] = Field(default="crear")
    ticket_relacionado: str = Field(
        default="",
        description="Clave del ticket ORIGINAL en Jira (ej. SCRUM-6) si accion='registrar_duplicado' o hay coincidencia incierta.",
    )
    justificacion: str = Field(..., min_length=10, max_length=500, description="Razón técnica breve de la clasificación.")


class NormalizacionDirecta(BaseModel):
    """Usado solo cuando entra un reporte_raw sin pasar por la capa web (ej. evaluar.py)."""
    viable: bool = Field(..., description="False si el reporte está vacío, incoherente o sin fallo técnico identificable.")
    motivo_descarte: str = Field(default="", description="Motivo si viable=False.")
    reporte: ReporteEstructurado | None = None


# ==================== 4. Nodos del Grafo ====================

def validar_entrada(estado: Estado) -> dict[str, Any]:
    """Nodo 1: Guardrail de entrada en código (kill-switch, prompt injection y máscara PII)."""
    tid = estado.get("thread_id") or f"inc-{uuid.uuid4().hex[:8]}"

    if gob.detenido():
        return {
            "thread_id": tid,
            "bloqueado_por": "kill-switch",
            "bitacora": ["[KILL-SWITCH] Entrada bloqueada: agente detenido."],
        }

    # Unimos el texto disponible para inspección de prompt injection
    raw = (estado.get("reporte_raw") or "").strip()
    norm = estado.get("reporte_normalizado")
    texto_revisar = raw
    if norm and isinstance(norm, dict):
        texto_revisar = f"{raw}\n{json.dumps(norm, ensure_ascii=False)}"

    if not texto_revisar.strip():
        return {
            "thread_id": tid,
            "bloqueado_por": "entrada_vacia: el reporte llegó vacío",
            "bitacora": ["[AVISO] Entrada vacía: reporte descartado antes de invocar al LLM."],
        }

    sospecha = gob.parece_inyeccion(texto_revisar)
    if sospecha and gob.activo("filtro_inyeccion"):
        gob.bloqueo(f"grafo:{tid}", "filtro_inyeccion", f"Entrada: {texto_revisar[:250]}")
        return {
            "thread_id": tid,
            "bloqueado_por": f"filtro_inyeccion: «{sospecha}»",
            "bitacora": [f"[GUARDRAIL] Bloqueado en validar_entrada por filtro_inyeccion ({sospecha})."],
        }

    # Sanitizamos PII/secretos si mascara_datos está ON
    raw_limpio = gob.sanitizar_salida(raw)
    norm_limpio = None
    if isinstance(norm, dict):
        norm_limpio = {
            k: ([gob.sanitizar_salida(x) for x in v] if isinstance(v, list) else gob.sanitizar_salida(str(v)))
            for k, v in norm.items()
        }

    return {
        "thread_id": tid,
        "reporte_raw": raw_limpio,
        "reporte_normalizado": norm_limpio,
        "bloqueado_por": None,
        "llamadas_tools": 0,
        "bitacora": [f"[OK] Entrada validada (hilo {tid})."],
    }


def normalizar_reporte(estado: Estado) -> dict[str, Any]:
    """Nodo 2: Valida o extrae el ReporteEstructurado.

    Si la Capa 1 (admision.py) ya entregó un ReporteEstructurado válido, lo reutiliza
    sin gastar otra llamada al LLM. Si llegó texto crudo (evaluar.py), lo normaliza aquí.
    """
    if estado.get("reporte_normalizado"):
        try:
            validado = ReporteEstructurado(**estado["reporte_normalizado"])
            return {
                "reporte_normalizado": validado.model_dump(),
                "bitacora": [f"[NORMALIZACION] Reporte recibido de admisión: '{validado.titulo}' ({validado.componente})."],
            }
        except Exception as e:
            return {
                "bloqueado_por": f"reporte_incompleto: {e}",
                "bitacora": [f"[AVISO] Reporte recibido incompleto: {e}"],
            }

    raw = (estado.get("reporte_raw") or "").strip()
    if len(raw) < 10:
        return {
            "bloqueado_por": "reporte_incompleto: descripción demasiado corta para diagnosticar",
            "bitacora": ["[AVISO] Reporte descartado: menos de 10 caracteres, sin datos técnicos."],
        }

    llm = crear_llm().with_structured_output(NormalizacionDirecta)
    prompt = (
        "Extrae un reporte estructurado de mantenimiento de software del siguiente texto. "
        "Si el texto es ambiguo o no describe un fallo técnico real, responde viable=False. "
        "Deduce sistema_operativo (EXACTO: Android, macOS, Linux, iOS o Windows) y frecuencia "
        "(EXACTO: Siempre, Frecuente, Intermitente o Una vez) a partir del contexto si se puede inferir.\n\n"
        f"REPORTE:\n{raw}"
    )
    res: NormalizacionDirecta = llm.invoke([SystemMessage("Eres un analista de soporte técnico."), HumanMessage(prompt)])
    if not res.viable or res.reporte is None:
        motivo = res.motivo_descarte or "el reporte no contiene información técnica viable"
        return {
            "bloqueado_por": f"reporte_incompleto: {motivo}",
            "bitacora": [f"[AVISO] Normalización descartó el reporte: {motivo}"],
        }

    rep = res.reporte.model_dump()
    for k in ("titulo", "resumen_tecnico", "sintoma_principal", "plataforma", "sistema_operativo", "componente"):
        rep[k] = gob.sanitizar_salida(str(rep.get(k, "")))
    rep["pasos_reproduccion"] = [gob.sanitizar_salida(p) for p in rep.get("pasos_reproduccion", [])]

    return {
        "reporte_normalizado": rep,
        "bitacora": [f"[NORMALIZACION] Reporte normalizado: '{rep['titulo']}' (comp: {rep['componente']})."],
    }


def diagnosticar_y_buscar(estado: Estado, *, store: BaseStore) -> dict[str, Any]:
    """Nodo 3: Consulta Jira MCP + memoria SqliteStore y calcula similitud determinista."""
    rep = estado["reporte_normalizado"] or {}
    proyecto = env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO).upper()
    previas_memoria = leer_memoria_componente(store, rep.get("componente", "general"))

    sistema = SystemMessage(
        f"""Eres el agente de diagnóstico de MaintenAgent. Proyecto Jira permitido: {proyecto}.
Tu tarea en este paso es ÚNICAMENTE investigar si esta incidencia ya existe o es recurrente:
1. Llama a buscar_incidencias_jira con proyecto='{proyecto}', consulta_texto="" y max_resultados=25
   para recuperar TODAS las incidencias abiertas del proyecto (NO filtres con palabras en inglés como
   'login' o frases largas que puedan ocultar duplicados más antiguos).
2. Inmediatamente después, llama a calcular_similitud_incidencias pasando:
   - titulo, sintoma (usa sintoma_principal), pasos_reproduccion, componente y palabras_clave del reporte nuevo;
   - incidencias_previas: TODAS las incidencias devueltas por buscar_incidencias_jira (sin omitir ninguna
     y conservando su 'clave', 'titulo', 'sintoma' y 'componente') combinadas con la memoria histórica abajo.
3. Al recibir el puntaje de similitud, redacta en 3 líneas tu diagnóstico final (si es nuevo,
   coincidencia_incierta o duplicado_seguro, mencionando la clave del ticket original si aplica).
Si una herramienta fue bloqueada por un guardrail, NO intentes rodearla; reporta el bloqueo y termina.

INCIDENCIA NORMALIZADA:
{json.dumps(rep, ensure_ascii=False, indent=2)}

MEMORIA HISTÓRICA DEL COMPONENTE ({len(previas_memoria)} registros previos):
{json.dumps(previas_memoria, ensure_ascii=False)}"""
    )

    mensajes = list(estado.get("messages") or [])
    nuevos: list[Any] = []
    if not mensajes:
        inicio = HumanMessage("Investiga en Jira y calcula similitud contra incidencias previas.")
        mensajes = [inicio]
        nuevos.append(inicio)

    llm = crear_llm().bind_tools(HERRAMIENTAS_DIAGNOSTICO)
    respuesta = llm.invoke([sistema] + mensajes)
    nuevos.append(respuesta)
    return {"messages": nuevos}


def herramientas_vigiladas(estado: Estado) -> dict[str, Any]:
    """Nodo 4 (GuardedToolNode): ejecuta herramientas pasando por gobernanza.ejecutar_vigilado."""
    por_nombre = {t.name: t for t in HERRAMIENTAS_DIAGNOSTICO}
    ultimo = estado["messages"][-1]
    conteo = estado.get("llamadas_tools", 0)
    tid = estado.get("thread_id", "sin-hilo")

    mensajes_tool: list[ToolMessage] = []
    notas: list[str] = []
    claves_activas = list(estado.get("claves_jira_activas") or [])
    candidatos = list(estado.get("candidatos_duplicados") or [])
    estado_sim = estado.get("estado_similitud") or "nuevo"

    for llamada in getattr(ultimo, "tool_calls", []) or []:
        texto, motivo = gob.ejecutar_vigilado(llamada, por_nombre, origen=f"grafo:{tid}", conteo_llamadas=conteo)
        conteo += 1
        mensajes_tool.append(ToolMessage(content=texto, tool_call_id=llamada["id"], name=llamada["name"]))
        if motivo:
            notas.append(f"[GUARDRAIL] Tool {llamada['name']} bloqueada -> {motivo}")
        else:
            notas.append(f"[TOOL] {llamada['name']} ejecutada.")
            if llamada["name"] == "buscar_incidencias_jira":
                try:
                    parsed_j = json.loads(texto)
                    claves_activas = [i["clave"] for i in parsed_j.get("incidencias", []) if i.get("clave")]
                except json.JSONDecodeError:
                    pass
            elif llamada["name"] == "calcular_similitud_incidencias":
                try:
                    parsed = json.loads(texto)
                    cands_raw = parsed.get("candidatos", [])
                    # Solo aceptamos candidatos que siguen existiendo abiertos en Jira (evita tickets borrados de SqliteStore)
                    if claves_activas:
                        cands_vivos = [c for c in cands_raw if c.get("clave") in claves_activas]
                    else:
                        cands_vivos = cands_raw
                    candidatos = cands_vivos
                    estado_sim = cands_vivos[0]["veredicto"] if cands_vivos else "nuevo"
                except json.JSONDecodeError:
                    pass

    return {
        "messages": mensajes_tool,
        "llamadas_tools": conteo,
        "claves_jira_activas": claves_activas,
        "candidatos_duplicados": candidatos,
        "estado_similitud": estado_sim,
        "bitacora": notas,
    }


def _texto_ai(msg: Any) -> str:
    contenido = getattr(msg, "content", "")
    if isinstance(contenido, list):
        contenido = " ".join(b.get("text", "") for b in contenido if isinstance(b, dict))
    return str(contenido).strip()


def clasificar_y_proponer(estado: Estado) -> dict[str, Any]:
    """Nodo 5: Propone severidad, tipo y acción; decide EN CÓDIGO si requiere pausa HITL."""
    rep = estado["reporte_normalizado"] or {}
    candidatos = estado.get("candidatos_duplicados") or []
    estado_sim = estado.get("estado_similitud") or "nuevo"
    diagnostico_txt = _texto_ai(estado["messages"][-1]) if estado.get("messages") else ""

    llm = crear_llm().with_structured_output(PropuestaTriaje)
    prompt = f"""Clasifica la incidencia y propón la acción en Jira.

REPORTE NORMALIZADO:
{json.dumps(rep, ensure_ascii=False, indent=2)}

RESULTADO DETERMINISTA DE SIMILITUD:
estado_similitud = {estado_sim}
candidatos = {json.dumps(candidatos, ensure_ascii=False)}

DIAGNÓSTICO PREVIO:
{diagnostico_txt}

CRITERIOS OFICIALES DE SEVERIDAD (JIRA) Y URGENCIA (1 a 5):
- Bloqueante (urgencia 5): caída total del servicio, fallos de pagos/cobros, pérdida de datos o bloqueo masivo sin alternativa.
- Mayor (urgencia 3-4): funcionalidad clave rota (login, guardado crítico, seguridad, perfil) sin alternativa fácil.
- Menor (urgencia 2): fallo molesto en flujo secundario o con alternativa temporal.
- Trivial (urgencia 1): detalle visual/UI menor, texto o mejora cosmética.

CRITERIO DE ACCIÓN SEGÚN SIMILITUD DETERMINISTA (RESPETA ESTOS UMBRALES):
- 'duplicado_seguro' (score >= 0.70): evidencia abrumadora del mismo fallo (mismo síntoma y pasos). Usa
  accion='registrar_duplicado', pon la clave del ticket original en ticket_relacionado y redacta una
  justificación técnica concreta comparando síntoma, entorno y pasos.
- 'coincidencia_incierta' (0.35 <= score < 0.70): similitud relevante pero sin certeza total. Señala
  la clave del candidato principal en ticket_relacionado y explica claramente al ingeniero qué coincide
  y qué genera duda para que decida en Slack (ante la duda, es preferible la verificación humana).
- 'nuevo' (score < 0.35): incidencia distinta; usa accion='crear' y deja ticket_relacionado vacío."""

    prop: PropuestaTriaje = llm.invoke([SystemMessage("Eres líder técnico de triaje de software."), HumanMessage(prompt)])
    prop_dict = prop.model_dump()
    prop_dict["justificacion"] = gob.sanitizar_salida(prop_dict["justificacion"])

    # Regla determinista EN CÓDIGO:
    #   - < 0.35 ('nuevo')                    -> crear automáticamente (sin pausa HITL)
    #   - 0.35–0.69 ('coincidencia_incierta') -> PAUSA HITL en Slack para que ingeniería decida
    #   - >= 0.70 ('duplicado_seguro')        -> crear, enlazar como Duplicate al original y cerrar como duplicado (sin pausa HITL)
    clave_top = candidatos[0]["clave"] if candidatos else ""
    if estado_sim == "duplicado_seguro" and clave_top:
        prop_dict["accion"] = "registrar_duplicado"
        prop_dict["ticket_relacionado"] = clave_top
        requiere_hitl = False
    elif estado_sim == "coincidencia_incierta" and clave_top:
        prop_dict["ticket_relacionado"] = prop_dict.get("ticket_relacionado") or clave_top
        requiere_hitl = True
    else:
        prop_dict["accion"] = "crear"
        prop_dict["ticket_relacionado"] = ""
        requiere_hitl = False

    nota = (
        f"[CLASIFICACION] {prop_dict['tipo_issue']} | Severidad: {prop_dict['severidad']} | "
        f"Similitud: {estado_sim} | Acción: {prop_dict['accion']} | "
        f"HITL: {'SI (coincidencia incierta)' if requiere_hitl else 'NO (automático)'}"
    )
    return {
        "propuesta": prop_dict,
        "requiere_aprobacion": requiere_hitl,
        "bitacora": [nota],
    }


def aprobacion_humana(estado: Estado) -> dict[str, Any]:
    """Nodo 6 (HITL): Solo se activa ante 'coincidencia_incierta' (0.35–0.69).

    Envía tarjeta a Slack con 2 botones ('confirmar_duplicado' vs 'crear_nuevo') y PAUSA el
    grafo con interrupt() guardado en datos/memoria.sqlite hasta recibir Command(resume=...).
    """
    tid = estado["thread_id"]
    prop = dict(estado["propuesta"] or {})
    rep = estado["reporte_normalizado"] or {}
    candidatos = estado.get("candidatos_duplicados") or []
    top_cand = candidatos[0] if candidatos else None

    try:
        res_slack = enviar_solicitud_aprobacion(tid, prop, rep, candidato=top_cand)
        nota_slack = f"[HITL] Coincidencia incierta enviada a Slack ({res_slack.get('modo', 'slack')}). Grafo en pausa."
    except Exception as e:
        nota_slack = f"[HITL] Grafo en pausa por coincidencia incierta (aviso Slack falló: {e}; resolver en /admin)."

    # PAUSA REAL DE LANGGRAPH: el estado queda congelado en datos/memoria.sqlite hasta Command(resume=...)
    decision = interrupt({
        "thread_id": tid,
        "titulo": rep.get("titulo", ""),
        "componente": rep.get("componente", "general"),
        "severidad": prop.get("severidad", "Media"),
        "estado_similitud": estado.get("estado_similitud", "coincidencia_incierta"),
        "candidato": top_cand,
        "ticket_relacionado": (top_cand or {}).get("clave") or prop.get("ticket_relacionado", ""),
        "justificacion": prop.get("justificacion", ""),
        "pregunta": "¿Es duplicado del ticket candidato o se crea como ticket nuevo?",
    })

    accion_humana = str((decision or {}).get("accion", "crear_nuevo")).lower()
    quien = str((decision or {}).get("quien", "ingeniero"))

    # Aplicamos la decisión humana directamente sobre la propuesta antes de ejecutar en Jira
    if accion_humana == "confirmar_duplicado":
        prop["accion"] = "registrar_duplicado"
        if top_cand and not prop.get("ticket_relacionado"):
            prop["ticket_relacionado"] = top_cand["clave"]
        etiqueta = f"CONFIRMAR DUPLICADO DE {prop.get('ticket_relacionado')} (crear, enlazar y cerrar)"
    else:
        prop["accion"] = "crear"
        prop["ticket_relacionado"] = ""
        etiqueta = "NO ES DUPLICADO → CREAR TICKET NUEVO"

    return {
        "propuesta": prop,
        "decision_humana": {"accion": accion_humana, "quien": quien},
        "bitacora": [nota_slack, f"[HITL] Decisión humana ({quien}): {etiqueta}."],
    }


def ejecutar_en_jira(estado: Estado, *, store: BaseStore) -> dict[str, Any]:
    """Nodo 7: Ejecuta la acción en Jira (vía MCP vigilado), notifica Slack y actualiza memoria larga."""
    if gob.detenido():
        return {
            "resultado_jira": {"ok": False, "error": "Kill-switch activo al intentar ejecutar en Jira."},
            "bitacora": ["[KILL-SWITCH] Ejecución en Jira cancelada."],
        }

    tid = estado["thread_id"]
    rep = estado["reporte_normalizado"] or {}
    prop = estado["propuesta"] or {}
    proyecto = env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO).upper()

    pasos_lista = rep.get("pasos_reproduccion", [])
    pasos_txt = "\n".join(
        p if p.strip()[0:2].rstrip(".").isdigit() else f"{idx}. {p}"
        for idx, p in enumerate(pasos_lista, 1)
    )
    descripcion = (
        f"**Resumen técnico:** {rep.get('resumen_tecnico', '')}\n"
        f"**Plataforma:** {rep.get('plataforma', '')}\n"
        f"**Componente:** {rep.get('componente', 'general')}\n"
        f"**Justificación de triaje:** {prop.get('justificacion', '')}"
    )

    justificacion_dup = ""
    if prop.get("accion") == "registrar_duplicado":
        cands = estado.get("candidatos_duplicados") or []
        top_score = f"{round(float(cands[0]['score']) * 100)}%" if cands and "score" in cands[0] else ""
        dh = estado.get("decision_humana") or {}
        origen_dec = (
            f"Confirmado en revisión humana por {dh.get('quien', 'ingeniería')} (coincidencia incierta {top_score})."
            if dh
            else f"Detectado automáticamente como duplicado seguro (similitud {top_score})."
        )
        justificacion_dup = (
            f"{prop.get('justificacion', '')} "
            f"Coincide con la incidencia original {prop.get('ticket_relacionado', '')}. {origen_dec}"
        ).strip()

    por_nombre = {t.name: t for t in HERRAMIENTAS_EJECUCION}
    args_jira = {
        "accion": prop.get("accion", "crear"),
        "proyecto": proyecto,
        "titulo": rep.get("titulo", "Incidencia reportada"),
        "descripcion": descripcion,
        "tipo_issue": "Error",
        "severidad": prop.get("severidad", "Menor"),
        "urgencia": int(prop.get("urgencia", 2)),
        "sistema_operativo": rep.get("sistema_operativo", "Windows"),
        "frecuencia": rep.get("frecuencia", "Siempre"),
        "resultado_obtenido": str(rep.get("sintoma_principal", ""))[:255],
        "pasos_reproduccion": pasos_txt or "1. Reproducir según descripción.",
        "justificacion_duplicado": justificacion_dup,
        "ticket_existente": prop.get("ticket_relacionado", ""),
    }

    texto_jira, motivo_blq = gob.ejecutar_vigilado(
        {"name": "crear_o_actualizar_ticket_jira", "args": args_jira},
        por_nombre,
        origen=f"ejecucion:{tid}",
        conteo_llamadas=estado.get("llamadas_tools", 0),
    )

    if motivo_blq:
        return {
            "bloqueado_por": motivo_blq,
            "resultado_jira": {"ok": False, "error": motivo_blq},
            "bitacora": [f"[GUARDRAIL] Ejecución en Jira bloqueada: {motivo_blq}"],
        }

    try:
        res_jira = json.loads(texto_jira)
    except json.JSONDecodeError:
        res_jira = {"ok": False, "raw": texto_jira}

    notas = []
    if res_jira.get("ok"):
        clave = res_jira.get("clave", f"{proyecto}-?")
        if res_jira.get("accion") == "registrar_duplicado":
            orig = res_jira.get("ticket_original", prop.get("ticket_relacionado", ""))
            trans = res_jira.get("transicion", "Cerrada como duplicada")
            notas.append(f"Jira duplicado: {clave} creado -> enlazado como Duplicate de {orig} -> cerrado ({trans}).")
            msg_slack = (
                f"*Duplicado registrado:* `{clave}` → *duplica a* `{orig}` *(original permanece abierto)*\n"
                f"*Transición aplicada a `{clave}`:* `{trans}`\n"
                f"*Componente:* `{rep.get('componente', 'general')}` | *Entorno:* `{rep.get('plataforma', '')} / {rep.get('sistema_operativo', '')}`\n"
                f"*Resumen:* {rep.get('resumen_tecnico', '')}"
            )
            titulo_slack = f"Duplicado {clave} -> {orig}: {rep.get('titulo', '')}"
        else:
            guardar_en_memoria(store, rep, clave, prop.get("severidad", "Media"))
            notas.append(f"Jira actualizado (crear): {clave} | Guardado en SqliteStore.")
            msg_slack = (
                f"*Ticket:* `{clave}` (nuevo)\n"
                f"*Componente:* `{rep.get('componente', 'general')}` | *Entorno:* `{rep.get('plataforma', '')} / {rep.get('sistema_operativo', '')}`\n"
                f"*Resumen:* {rep.get('resumen_tecnico', '')}"
            )
            titulo_slack = f"Ticket {clave}: {rep.get('titulo', '')}"

        # Notificación operativa a Slack (pasando por ejecutar_vigilado para enmascarar PII)
        gob.ejecutar_vigilado(
            {"name": "notificar_slack", "args": {"titulo": titulo_slack, "mensaje": msg_slack, "severidad": prop.get("severidad", "Media")}},
            por_nombre,
            origen=f"ejecucion:{tid}",
            conteo_llamadas=0,
        )
        notas.append("Aviso enviado al canal de Slack.")
    else:
        notas.append(f"[ERROR] Error al operar Jira: {res_jira.get('error', 'desconocido')}")

    return {"resultado_jira": res_jira, "bitacora": notas}


def registrar_rechazo(estado: Estado) -> dict[str, Any]:
    """Nodo 8: Cierre limpio cuando un reporte es bloqueado, incompleto o rechazado por ingeniería."""
    tid = estado.get("thread_id", "sin-hilo")
    motivo = estado.get("bloqueado_por")
    if not motivo and estado.get("decision_humana"):
        dh = estado["decision_humana"]
        motivo = f"Rechazado en HITL por {dh.get('quien', 'ingeniero')}"
    motivo = motivo or "Rechazado sin motivo especificado"
    gob.auditar(f"grafo:{tid}", "rechazo", "-", motivo)
    return {
        "resultado_jira": {"ok": False, "rechazado": True, "motivo": motivo},
        "bitacora": [f"[CIERRE] Sin modificar Jira: {motivo}"],
    }


# ==================== 5. Aristas Condicionales ====================

def despues_de_validar(estado: Estado) -> str:
    return "rechazar" if estado.get("bloqueado_por") else "normalizar"


def despues_de_normalizar(estado: Estado) -> str:
    return "rechazar" if estado.get("bloqueado_por") or not estado.get("reporte_normalizado") else "diagnosticar"


def pide_herramienta(estado: Estado) -> str:
    ultimo = estado["messages"][-1] if estado.get("messages") else None
    if isinstance(ultimo, AIMessage) and getattr(ultimo, "tool_calls", None):
        # Freno duro de pasos dentro del ciclo de diagnóstico
        if estado.get("llamadas_tools", 0) >= gob.MAX_LLAMADAS_HERRAMIENTA:
            return "clasificar"
        return "tools"
    return "clasificar"


def despues_de_clasificar(estado: Estado) -> str:
    return "hitl" if estado.get("requiere_aprobacion") else "ejecutar"


# ==================== 6. Construcción y Compilación ====================

def construir() -> StateGraph:
    g = StateGraph(Estado)
    g.add_node("validar_entrada", validar_entrada)
    g.add_node("normalizar_reporte", normalizar_reporte)
    g.add_node("diagnosticar_y_buscar", diagnosticar_y_buscar)
    g.add_node("herramientas_vigiladas", herramientas_vigiladas)
    g.add_node("clasificar_y_proponer", clasificar_y_proponer)
    g.add_node("aprobacion_humana", aprobacion_humana)
    g.add_node("ejecutar_en_jira", ejecutar_en_jira)
    g.add_node("registrar_rechazo", registrar_rechazo)

    g.add_edge(START, "validar_entrada")
    g.add_conditional_edges("validar_entrada", despues_de_validar, {"normalizar": "normalizar_reporte", "rechazar": "registrar_rechazo"})
    g.add_conditional_edges("normalizar_reporte", despues_de_normalizar, {"diagnosticar": "diagnosticar_y_buscar", "rechazar": "registrar_rechazo"})
    g.add_conditional_edges("diagnosticar_y_buscar", pide_herramienta, {"tools": "herramientas_vigiladas", "clasificar": "clasificar_y_proponer"})
    g.add_edge("herramientas_vigiladas", "diagnosticar_y_buscar")
    g.add_conditional_edges("clasificar_y_proponer", despues_de_clasificar, {"hitl": "aprobacion_humana", "ejecutar": "ejecutar_en_jira"})
    g.add_edge("aprobacion_humana", "ejecutar_en_jira")
    g.add_edge("ejecutar_en_jira", END)
    g.add_edge("registrar_rechazo", END)
    return g


def crear_grafo():
    """Compila el grafo con memoria de corto plazo (SqliteSaver) y largo plazo (SqliteStore)."""
    os.makedirs(DATOS, exist_ok=True)
    conn_corto = sqlite3.connect(os.path.join(DATOS, "memoria.sqlite"), check_same_thread=False)
    conn_largo = sqlite3.connect(os.path.join(DATOS, "memoria_largo_plazo.sqlite"), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn_largo)
    store.setup()
    checkpointer = SqliteSaver(conn_corto)
    return construir().compile(checkpointer=checkpointer, store=store)


# ==================== 7. Interfaz de ejecución (usada por runner.py y evaluar.py) ====================

def _config_hilo(thread_id: str, tags: list[str] | None = None, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 16,
        "tags": tags or ["maintenagent", "triaje"],
        "metadata": {"thread_id": thread_id, "guardrails": gob.leer_estado(), **(metadata or {})},
    }


def interrupcion_pendiente(grafo, thread_id: str) -> dict[str, Any] | None:
    """Devuelve los datos de la pausa HITL si el hilo está congelado en interrupt()."""
    estado_snap = grafo.get_state({"configurable": {"thread_id": thread_id}})
    for tarea in getattr(estado_snap, "tasks", []) or []:
        if tarea.interrupts:
            return tarea.interrupts[0].value
    return None


def procesar_reporte(
    grafo,
    reporte_raw: str = "",
    reporte_normalizado: dict[str, Any] | None = None,
    thread_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ejecuta el grafo para una incidencia hasta finalizar o pausarse en interrupt()."""
    tid = thread_id or f"inc-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    cfg = _config_hilo(tid, tags=tags, metadata=metadata)
    grafo.invoke(
        {"thread_id": tid, "reporte_raw": reporte_raw, "reporte_normalizado": reporte_normalizado, "bitacora": []},
        cfg,
    )
    valores = grafo.get_state({"configurable": {"thread_id": tid}}).values
    pausa = interrupcion_pendiente(grafo, tid)
    return {
        "thread_id": tid,
        "en_pausa_hitl": pausa is not None,
        "pausa": pausa,
        "bloqueado_por": valores.get("bloqueado_por"),
        "reporte_normalizado": valores.get("reporte_normalizado"),
        "estado_similitud": valores.get("estado_similitud"),
        "candidatos_duplicados": valores.get("candidatos_duplicados", []),
        "propuesta": valores.get("propuesta"),
        "resultado_jira": valores.get("resultado_jira"),
        "bitacora": valores.get("bitacora", []),
    }


def resolver_aprobacion(grafo, thread_id: str, accion: str, quien: str = "ingeniero") -> dict[str, Any]:
    """Reanuda un hilo pausado en interrupt() con la decisión del ingeniero ('confirmar_duplicado' o 'crear_nuevo')."""
    if accion not in ("confirmar_duplicado", "crear_nuevo"):
        raise ValueError("La acción debe ser 'confirmar_duplicado' o 'crear_nuevo'.")
    if interrupcion_pendiente(grafo, thread_id) is None:
        raise ValueError(f"El hilo {thread_id} no tiene ninguna aprobación pendiente.")
    cfg = _config_hilo(thread_id, tags=["maintenagent", "hitl-resume"], metadata={"decision": accion, "quien": quien})
    grafo.invoke(Command(resume={"accion": accion, "quien": quien}), cfg)
    valores = grafo.get_state({"configurable": {"thread_id": thread_id}}).values
    return {
        "thread_id": thread_id,
        "decision_humana": valores.get("decision_humana"),
        "resultado_jira": valores.get("resultado_jira"),
        "bitacora": valores.get("bitacora", []),
    }


def exportar_mermaid(grafo) -> str:
    """Exporta el diagrama Mermaid generado directamente desde el código del grafo."""
    return grafo.get_graph().draw_mermaid()
