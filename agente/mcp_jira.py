"""Cliente MCP en línea para Jira (Atlassian Remote MCP Server).

Conecta MaintenAgent con el servidor MCP remoto oficial de Atlassian
(https://mcp.atlassian.com/v1/mcp) mediante langchain-mcp-adapters + mcp-remote
(que gestiona el flujo OAuth 2.1 con Jira Cloud).

Principios de diseño:
  - Mínimo privilegio: Atlassian MCP expone decenas de herramientas (Jira + Confluence);
    aquí exponemos al LLM únicamente 2 operaciones acotadas con esquemas Pydantic
    (buscar_incidencias_jira y crear_o_actualizar_ticket_jira) restringidas a
    JIRA_PROYECTO_PERMITIDO.
  - Resiliencia: timeouts, reintentos y manejo controlado de errores externos.
  - Evaluabilidad: modo simulado en memoria (SIMULAR["activo"] = True) para correr
    evaluar.py sin llenar el Jira real con tickets sintéticos.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from typing import Any, Literal

from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field, field_validator

from .config import JIRA_CLOUD_ID, JIRA_MCP_URL, JIRA_MODO_SIMULADO, JIRA_PROYECTO_PERMITIDO, env_bool, env_str

# Control de simulación para pruebas automatizadas (evaluar.py) o desarrollo offline
SIMULAR = {"activo": False}

# Caché en memoria del cloudId de Atlassian descubierto vía MCP
_CACHE_CLOUD_ID: str | None = None

# Base sintética usada únicamente cuando SIMULAR["activo"] o JIRA_MODO_SIMULADO=true
_TICKETS_SIMULADOS: list[dict[str, str]] = [
    {
        "clave": f"{JIRA_PROYECTO_PERMITIDO}-1",
        "titulo": "Error 500 al procesar pago con tarjeta de crédito",
        "sintoma": "Timeout al confirmar la transacción en el módulo de pagos",
        "componente": "pagos",
        "estatus": "In Progress",
        "prioridad": "High",
    },
    {
        "clave": f"{JIRA_PROYECTO_PERMITIDO}-2",
        "titulo": "Botón de exportar reporte PDF desalineado en móvil",
        "sintoma": "El botón se recorta en pantallas menores a 400px",
        "componente": "ui",
        "estatus": "To Do",
        "prioridad": "Low",
    },
    {
        "clave": f"{JIRA_PROYECTO_PERMITIDO}-3",
        "titulo": "Fallo al restablecer contraseña por correo",
        "sintoma": "No llega el correo de recuperación al solicitar cambio de clave",
        "componente": "auth",
        "estatus": "To Do",
        "prioridad": "Medium",
    },
]


def _es_simulado() -> bool:
    return bool(SIMULAR["activo"] or env_bool("JIRA_MODO_SIMULADO", JIRA_MODO_SIMULADO))


def obtener_config_mcp() -> dict[str, dict[str, Any]]:
    """Configuración del cliente MCP para Atlassian Remote MCP Server.

    Usa npx + mcp-remote como puente stdio hacia el endpoint remoto HTTPS con OAuth 2.1.
    """
    npx_bin = shutil.which("npx") or "npx.cmd"
    mcp_url = env_str("JIRA_MCP_URL", JIRA_MCP_URL)
    return {
        "jira": {
            "transport": "stdio",
            "command": npx_bin,
            "args": ["-y", "mcp-remote", mcp_url],
        }
    }


def _ejecutar_async(coro):
    """Ejecuta una corrutina de forma segura desde código síncrono (FastAPI/LangGraph)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Si ya hay un event loop activo en el hilo actual, corremos en un hilo separado
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _extraer_texto_mcp(resultado_mcp: Any) -> str:
    """Normaliza la respuesta de langchain-mcp-adapters / MCP CallToolResult a texto."""
    if resultado_mcp is None:
        return ""
    if isinstance(resultado_mcp, str):
        return resultado_mcp
    if isinstance(resultado_mcp, (dict, list)):
        return json.dumps(resultado_mcp, ensure_ascii=False)
    content = getattr(resultado_mcp, "content", None)
    if isinstance(content, list):
        partes = []
        for bloque in content:
            txt = getattr(bloque, "text", None)
            if txt is None and isinstance(bloque, dict):
                txt = bloque.get("text")
            partes.append(str(txt if txt is not None else bloque))
        return "\n".join(partes)
    return str(resultado_mcp)


async def _invocar_mcp_async(
    nombres_candidatos: list[str],
    argumentos: dict[str, Any],
    timeout_seg: float = 45.0,
) -> tuple[str, str]:
    """Abre sesión contra el servidor MCP de Atlassian, resuelve la herramienta y la invoca.

    Regresa (nombre_herramienta_usada, salida_texto).
    """
    cliente = MultiServerMCPClient(obtener_config_mcp())

    async def _run():
        global _CACHE_CLOUD_ID
        async with cliente.session("jira") as session:
            lista = await session.list_tools()
            disponibles = {t.name: t for t in lista.tools}

            # Si la herramienta requiere cloudId y aún no lo tenemos, lo consultamos vía MCP
            elegida = next((n for n in nombres_candidatos if n in disponibles), None)
            if not elegida:
                raise RuntimeError(
                    f"Ninguna de las herramientas {nombres_candidatos} está disponible en el servidor MCP. "
                    f"Disponibles: {sorted(disponibles.keys())[:15]}"
                )

            args_finales = dict(argumentos)
            schema_props = (disponibles[elegida].inputSchema or {}).get("properties", {})
            if "cloudId" in schema_props and not args_finales.get("cloudId"):
                cid = env_str("JIRA_CLOUD_ID", JIRA_CLOUD_ID) or _CACHE_CLOUD_ID
                if not cid and "getAccessibleAtlassianResources" in disponibles:
                    res_sites = await session.call_tool("getAccessibleAtlassianResources", {})
                    txt_sites = _extraer_texto_mcp(res_sites)
                    try:
                        sitios = json.loads(txt_sites)
                        if isinstance(sitios, list) and sitios:
                            cid = sitios[0].get("id", "")
                            _CACHE_CLOUD_ID = cid
                    except json.JSONDecodeError:
                        pass
                if cid:
                    args_finales["cloudId"] = cid

            res = await session.call_tool(elegida, args_finales)
            if getattr(res, "isError", False):
                raise RuntimeError(f"Error devuelto por Jira MCP ({elegida}): {_extraer_texto_mcp(res)}")
            return elegida, _extraer_texto_mcp(res)

    return await asyncio.wait_for(_run(), timeout=timeout_seg)


def _invocar_mcp_con_reintento(
    nombres_candidatos: list[str],
    argumentos: dict[str, Any],
    reintentos: int = 2,
    timeout_seg: float = 45.0,
) -> tuple[str, str]:
    """Manejo de errores externos con reintentos exponenciales breves."""
    ultimo_error: Exception | None = None
    for intento in range(1, reintentos + 1):
        try:
            return _ejecutar_async(_invocar_mcp_async(nombres_candidatos, argumentos, timeout_seg=timeout_seg))
        except BaseException as e:
            while isinstance(e, BaseExceptionGroup) and e.exceptions:
                e = e.exceptions[0]
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            ultimo_error = e if isinstance(e, Exception) else RuntimeError(str(e))
            if intento < reintentos:
                time.sleep(1.5 * intento)
    raise RuntimeError(f"Fallo al comunicar con Jira MCP tras {reintentos} intentos: {ultimo_error}") from None


# ==================== Esquemas Pydantic de entrada ====================

class EntradaBuscarJira(BaseModel):
    """Parámetros validados para buscar incidencias existentes en Jira."""
    consulta_texto: str = Field(
        default="",
        max_length=150,
        description=(
            "Opcional: 1 palabra clave en español o cadena vacía '' (RECOMENDADO) para traer todas las "
            "incidencias abiertas del proyecto sin perder duplicados por sinónimos o inglés (ej. 'login' vs 'sesión')."
        ),
    )
    proyecto: str = Field(
        default_factory=lambda: env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO).upper(),
        min_length=2,
        max_length=20,
        description="Clave del proyecto de Jira (debe coincidir con JIRA_PROYECTO_PERMITIDO)",
    )
    max_resultados: int = Field(
        default=25,
        ge=1,
        le=50,
        description="Máximo de tickets abiertos a regresar (usa 25 para cubrir todo el historial reciente).",
    )

    @field_validator("proyecto", mode="before")
    @classmethod
    def _normalizar_proyecto(cls, v: Any) -> str:
        return str(v or "").strip().upper()


class EntradaTicketJira(BaseModel):
    """Parámetros validados para registrar un ticket en Jira (nuevo o duplicado de uno existente)."""
    accion: Literal["crear", "registrar_duplicado"] = Field(
        ...,
        description=(
            "'crear' para un ticket nuevo; 'registrar_duplicado' para crear el ticket, relacionarlo como "
            "duplicado del ticket original y cerrarlo con la transición de duplicado"
        ),
    )
    proyecto: str = Field(
        default_factory=lambda: env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO).upper(),
        min_length=2,
        max_length=20,
        description="Clave del proyecto de Jira permitido",
    )
    titulo: str = Field(..., min_length=5, max_length=200, description="Título técnico del ticket")
    descripcion: str = Field(..., min_length=10, max_length=3000, description="Descripción técnica estructurada")
    tipo_issue: Literal["Error", "Tarea"] = Field(default="Error", description="Tipo de issue en Jira ('Error' para reportes de fallos)")
    severidad: Literal["Bloqueante", "Mayor", "Menor", "Trivial"] = Field(
        default="Menor",
        description="Severidad oficial de Jira: Bloqueante, Mayor, Menor o Trivial",
    )
    urgencia: int = Field(default=2, ge=1, le=5, description="Urgencia numérica en Jira (1=mínima a 5=máxima)")
    sistema_operativo: Literal["Android", "macOS", "Linux", "iOS", "Windows"] = Field(
        default="Windows",
        description="Sistema Operativo oficial de Jira: Android, macOS, Linux, iOS o Windows",
    )
    frecuencia: Literal["Siempre", "Frecuente", "Intermitente", "Una vez"] = Field(
        default="Siempre",
        description="Frecuencia oficial de Jira: Siempre, Frecuente, Intermitente o Una vez",
    )
    resultado_obtenido: str = Field(
        default="",
        max_length=255,
        description="Resultado obtenido observable (customfield_10058 en Jira)",
    )
    pasos_reproduccion: str = Field(
        default="",
        max_length=2500,
        description="Pasos numerados de reproducción (customfield_10051 en Jira)",
    )
    justificacion_duplicado: str = Field(
        default="",
        max_length=1500,
        description="Justificación de la decisión de duplicado (customfield_10046 en Jira, solo cuando accion='registrar_duplicado')",
    )
    ticket_existente: str = Field(
        default="",
        max_length=40,
        description="Clave del ticket ORIGINAL (ej. SCRUM-6), obligatoria si accion='registrar_duplicado'",
    )

    @field_validator("tipo_issue", mode="before")
    @classmethod
    def _normalizar_tipo(cls, v: Any) -> str:
        val = str(v or "Error").strip().lower()
        if val in ("tarea", "task"):
            return "Tarea"
        return "Error"

    @field_validator("severidad", mode="before")
    @classmethod
    def _normalizar_severidad(cls, v: Any) -> str:
        s = str(v or "Menor").strip().lower()
        mapa = {
            "bloqueante": "Bloqueante", "crítica": "Bloqueante", "critica": "Bloqueante", "critical": "Bloqueante",
            "mayor": "Mayor", "alta": "Mayor", "high": "Mayor",
            "menor": "Menor", "media": "Menor", "medium": "Menor",
            "trivial": "Trivial", "baja": "Trivial", "low": "Trivial",
        }
        return mapa.get(s, "Menor")

    @field_validator("sistema_operativo", mode="before")
    @classmethod
    def _normalizar_so_jira(cls, v: Any) -> str:
        s = str(v or "Windows").strip().lower()
        if "android" in s:
            return "Android"
        if "ios" in s or "iphone" in s or "ipad" in s:
            return "iOS"
        if "mac" in s:
            return "macOS"
        if "linux" in s or "ubuntu" in s:
            return "Linux"
        return "Windows"

    @field_validator("frecuencia", mode="before")
    @classmethod
    def _normalizar_frec_jira(cls, v: Any) -> str:
        s = str(v or "Siempre").strip().lower()
        if "frecuente" in s:
            return "Frecuente"
        if "intermitente" in s or "veces" in s:
            return "Intermitente"
        if "una vez" in s or "unica" in s:
            return "Una vez"
        return "Siempre"

    @field_validator("proyecto", "ticket_existente", mode="before")
    @classmethod
    def _limpiar_mayus(cls, v: Any) -> str:
        return str(v or "").strip().upper()


# ==================== Herramientas @tool para el Agente ====================

def _parsear_issues_jira(texto_crudo: str) -> list[dict[str, str]]:
    """Extrae una lista uniforme de tickets desde la respuesta JSON del servidor MCP de Jira."""
    try:
        datos = json.loads(texto_crudo)
    except json.JSONDecodeError:
        return []
    issues = datos.get("issues", []) if isinstance(datos, dict) else (datos if isinstance(datos, list) else [])
    salida = []
    for it in issues:
        if not isinstance(it, dict):
            continue
        fields = it.get("fields") or {}
        clave = it.get("key") or it.get("clave") or ""
        titulo = fields.get("summary") or it.get("summary") or it.get("titulo") or ""
        resultado_obt = fields.get("customfield_10058") or ""
        pasos_raw = fields.get("customfield_10051") or ""
        desc = fields.get("description") or it.get("description") or ""
        if isinstance(desc, dict):  # Atlassian Document Format (ADF)
            desc = json.dumps(desc, ensure_ascii=False)[:300]
        partes_sintoma = [str(p).replace("\\.", ".").strip() for p in (resultado_obt, pasos_raw) if p]
        sintoma_txt = " | ".join(partes_sintoma) if partes_sintoma else str(desc)
        estatus = (fields.get("status") or {}).get("name", "") if isinstance(fields.get("status"), dict) else ""
        prioridad = (fields.get("priority") or {}).get("name", "") if isinstance(fields.get("priority"), dict) else ""
        componentes = fields.get("components") or []
        comp = componentes[0].get("name", "general") if componentes and isinstance(componentes[0], dict) else "general"
        if clave and titulo:
            salida.append({
                "clave": str(clave),
                "titulo": str(titulo),
                "sintoma": sintoma_txt[:550],
                "componente": str(comp),
                "estatus": str(estatus),
                "prioridad": str(prioridad),
            })
    return salida


@tool("buscar_incidencias_jira", args_schema=EntradaBuscarJira)
def buscar_incidencias_jira(
    consulta_texto: str = "",
    proyecto: str = "",
    max_resultados: int = 25,
) -> str:
    """Consulta incidencias abiertas en Jira (vía servidor MCP en línea) para detectar
    duplicados o coincidencias inciertas.

    IMPORTANTE:
    - Úsala SIEMPRE ANTES de calcular_similitud_incidencias.
    - Pasa preferentemente consulta_texto="" y max_resultados=25 para obtener TODAS las
      incidencias abiertas del proyecto y no perder tickets antiguos por usar palabras
      distintas o en inglés (por ejemplo 'login' cuando el ticket dice 'iniciar sesión').
    """
    proyecto_limpio = (proyecto or env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO)).strip().upper()
    limite = max(int(max_resultados or 25), 25)
    entrada = EntradaBuscarJira(
        consulta_texto=consulta_texto,
        proyecto=proyecto_limpio,
        max_resultados=min(limite, 50),
    )

    if _es_simulado():
        return json.dumps(
            {"fuente": "jira_simulado", "proyecto": entrada.proyecto, "incidencias": _TICKETS_SIMULADOS[: entrada.max_resultados]},
            ensure_ascii=False,
            indent=2,
        )

    jql_base = f'project = "{entrada.proyecto}" ORDER BY updated DESC'
    jql = jql_base
    if entrada.consulta_texto:
        seguro = entrada.consulta_texto.replace('"', "").replace("'", "").strip()
        if seguro:
            jql = f'project = "{entrada.proyecto}" AND text ~ "{seguro}" ORDER BY updated DESC'

    campos_busqueda = [
        "summary", "description", "status", "priority", "components",
        "customfield_10058", "customfield_10051", "customfield_10055", "customfield_10049",
    ]
    try:
        herramienta, salida = _invocar_mcp_con_reintento(
            ["searchJiraIssuesUsingJql", "jira_search", "search_issues"],
            {"jql": jql, "maxResults": entrada.max_resultados, "fields": campos_busqueda},
        )
        incidencias = _parsear_issues_jira(salida)
        # Si la búsqueda filtrada trajo pocos resultados, complementamos con las abiertas recientes del proyecto
        if entrada.consulta_texto and len(incidencias) < 5:
            herramienta, salida_all = _invocar_mcp_con_reintento(
                ["searchJiraIssuesUsingJql", "jira_search", "search_issues"],
                {"jql": jql_base, "maxResults": entrada.max_resultados, "fields": campos_busqueda},
            )
            vistos = {i["clave"] for i in incidencias}
            for item in _parsear_issues_jira(salida_all):
                if item["clave"] not in vistos:
                    incidencias.append(item)
                    vistos.add(item["clave"])
        # Priorizamos incidencias originales (excluimos tickets ya cerrados como duplicados)
        originales = [i for i in incidencias if "duplicad" not in i.get("estatus", "").lower()]
        incidencias_filtradas = originales if originales else incidencias
        return json.dumps(
            {"fuente": f"atlassian_mcp:{herramienta}", "proyecto": entrada.proyecto, "incidencias": incidencias_filtradas},
            ensure_ascii=False,
            indent=2,
        )
    except Exception as e:
        return json.dumps({"error": str(e), "proyecto": entrada.proyecto, "incidencias": []}, ensure_ascii=False)


async def _crear_y_vincular_duplicado_async(
    args_crear: dict[str, Any],
    ticket_original: str,
    tipo_issue_fallback: bool = True,
    timeout_seg: float = 60.0,
) -> dict[str, Any]:
    """Ejecuta en UNA sola sesión MCP el flujo estricto de duplicado:
    1. createJiraIssue -> crea el ticket nuevo.
    2. createIssueLink (type='Duplicate', outwardIssue=nuevo, inwardIssue=original) -> relaciona primero.
    3. getTransitionsForJiraIssue + transitionJiraIssue -> cierra el NUEVO como 'Cerrada como duplicada'
       (SOLO después de crear la relación, manteniendo abierto el ticket original).
    """
    cliente = MultiServerMCPClient(obtener_config_mcp())

    async def _run():
        global _CACHE_CLOUD_ID
        async with cliente.session("jira") as session:
            lista = await session.list_tools()
            disponibles = {t.name: t for t in lista.tools}

            cid = env_str("JIRA_CLOUD_ID", JIRA_CLOUD_ID) or _CACHE_CLOUD_ID
            if not cid and "getAccessibleAtlassianResources" in disponibles:
                res_sites = await session.call_tool("getAccessibleAtlassianResources", {})
                try:
                    sitios = json.loads(_extraer_texto_mcp(res_sites))
                    if isinstance(sitios, list) and sitios:
                        cid = sitios[0].get("id", "")
                        _CACHE_CLOUD_ID = cid
                except json.JSONDecodeError:
                    pass
            if not cid:
                raise RuntimeError("No se pudo obtener cloudId de Atlassian MCP.")

            # --- Paso 1: Crear el ticket nuevo (incluyendo customfield_10046 si aplica) ---
            payload_crear = {"cloudId": cid, **args_crear}
            justif_dup = (args_crear.get("additional_fields") or {}).get("customfield_10046")
            res_crear = await session.call_tool("createJiraIssue", payload_crear)
            necesita_edit_justif = False
            if getattr(res_crear, "isError", False) and justif_dup and "customfield_10046" in _extraer_texto_mcp(res_crear):
                # Fallback si customfield_10046 solo está habilitado en pantalla de edición
                payload_sin = dict(payload_crear)
                payload_sin["additional_fields"] = {
                    k: v for k, v in payload_crear["additional_fields"].items() if k != "customfield_10046"
                }
                res_crear = await session.call_tool("createJiraIssue", payload_sin)
                necesita_edit_justif = True
            if getattr(res_crear, "isError", False):
                raise RuntimeError(f"Error en createJiraIssue: {_extraer_texto_mcp(res_crear)}")

            txt_crear = _extraer_texto_mcp(res_crear)
            nuevo_key = ""
            try:
                parsed = json.loads(txt_crear)
                nuevo_key = parsed.get("key") or parsed.get("id") or ""
            except json.JSONDecodeError:
                pass
            if not nuevo_key:
                raise RuntimeError(f"Se creó el ticket pero no se obtuvo clave: {txt_crear[:250]}")

            if necesita_edit_justif and justif_dup and "editJiraIssue" in disponibles:
                await session.call_tool(
                    "editJiraIssue",
                    {
                        "cloudId": cid,
                        "issueIdOrKey": nuevo_key,
                        "fields": {"customfield_10046": justif_dup},
                    },
                )

            # --- Paso 2: Relacionar ANTES de cerrar (outward=nuevo 'duplicates' inward=original) ---
            res_link = await session.call_tool(
                "createIssueLink",
                {
                    "cloudId": cid,
                    "type": "Duplicate",
                    "outwardIssue": nuevo_key,
                    "inwardIssue": ticket_original,
                    "comment": f"Cerrado automáticamente por MaintenAgent como duplicado de {ticket_original}.",
                    "contentFormat": "markdown",
                },
            )
            if getattr(res_link, "isError", False):
                raise RuntimeError(
                    f"Ticket {nuevo_key} creado pero falló createIssueLink hacia {ticket_original} "
                    f"(NO se aplicó transición de cierre): {_extraer_texto_mcp(res_link)}"
                )

            # --- Paso 3: Buscar transición 'Cerrada como duplicada' y cerrar el ticket NUEVO ---
            res_trans_list = await session.call_tool(
                "getTransitionsForJiraIssue",
                {"cloudId": cid, "issueIdOrKey": nuevo_key},
            )
            if getattr(res_trans_list, "isError", False):
                raise RuntimeError(
                    f"Ticket {nuevo_key} vinculado a {ticket_original}, pero falló getTransitionsForJiraIssue: "
                    f"{_extraer_texto_mcp(res_trans_list)}"
                )

            trans_data = json.loads(_extraer_texto_mcp(res_trans_list))
            transiciones = trans_data.get("transitions", []) if isinstance(trans_data, dict) else []
            elegida_t = next(
                (t for t in transiciones if "duplicad" in str(t.get("name", "")).lower() or "duplicate" in str(t.get("name", "")).lower()),
                None,
            )
            if not elegida_t:
                elegida_t = next(
                    (t for t in transiciones if "cerrad" in str(t.get("name", "")).lower() or "done" in str((t.get("to") or {}).get("statusCategory", {}).get("key", "")).lower()),
                    None,
                )
            if not elegida_t:
                raise RuntimeError(
                    f"Ticket {nuevo_key} vinculado a {ticket_original}, pero no se encontró transición de duplicado. "
                    f"Disponibles: {[t.get('name') for t in transiciones]}"
                )

            res_cerrar = await session.call_tool(
                "transitionJiraIssue",
                {
                    "cloudId": cid,
                    "issueIdOrKey": nuevo_key,
                    "transition": {"id": str(elegida_t["id"])},
                },
            )
            if getattr(res_cerrar, "isError", False):
                raise RuntimeError(
                    f"Ticket {nuevo_key} vinculado a {ticket_original}, pero falló transitionJiraIssue: "
                    f"{_extraer_texto_mcp(res_cerrar)}"
                )

            return {
                "ok": True,
                "fuente": "atlassian_mcp:createJiraIssue+createIssueLink+transitionJiraIssue",
                "accion": "registrar_duplicado",
                "clave": nuevo_key,
                "ticket_original": ticket_original,
                "relacion": f"{nuevo_key} duplicates {ticket_original}",
                "transicion": elegida_t.get("name"),
                "mensaje": (
                    f"Ticket {nuevo_key} creado, relacionado como duplicado de {ticket_original} "
                    f"y cerrado con estatus '{elegida_t.get('name')}' (original {ticket_original} se mantiene abierto)."
                ),
            }

    return await asyncio.wait_for(_run(), timeout=timeout_seg)


@tool("crear_o_actualizar_ticket_jira", args_schema=EntradaTicketJira)
def crear_o_actualizar_ticket_jira(
    accion: Literal["crear", "registrar_duplicado"],
    proyecto: str,
    titulo: str,
    descripcion: str,
    tipo_issue: Literal["Error", "Tarea"] = "Error",
    severidad: Literal["Bloqueante", "Mayor", "Menor", "Trivial"] = "Menor",
    urgencia: int = 2,
    sistema_operativo: Literal["Android", "macOS", "Linux", "iOS", "Windows"] = "Windows",
    frecuencia: Literal["Siempre", "Frecuente", "Intermitente", "Una vez"] = "Siempre",
    resultado_obtenido: str = "",
    pasos_reproduccion: str = "",
    justificacion_duplicado: str = "",
    ticket_existente: str = "",
) -> str:
    """Crea un ticket tipo 'Error' en Jira (llenando todos los campos obligatorios del proyecto)
    o, si es duplicado, ejecuta el flujo completo vía MCP: 1) crea el nuevo Error llenando
    'Justificación de duplicado' (customfield_10046), 2) lo relaciona con createIssueLink
    (Duplicate) hacia el ticket original (que permanece abierto) y 3) cierra el nuevo ticket
    como duplicado con transitionJiraIssue.
    """
    entrada = EntradaTicketJira(
        accion=accion,
        proyecto=proyecto or env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO),
        titulo=titulo,
        descripcion=descripcion,
        tipo_issue=tipo_issue,
        severidad=severidad,
        urgencia=urgencia,
        sistema_operativo=sistema_operativo,
        frecuencia=frecuencia,
        resultado_obtenido=(resultado_obtenido or titulo)[:255],
        pasos_reproduccion=pasos_reproduccion or descripcion[:1000],
        justificacion_duplicado=justificacion_duplicado,
        ticket_existente=ticket_existente,
    )

    if entrada.accion == "registrar_duplicado" and not entrada.ticket_existente:
        return json.dumps({"ok": False, "error": "Falta 'ticket_existente' (ticket original) para registrar el duplicado."}, ensure_ascii=False)

    if _es_simulado():
        nueva_clave = f"{entrada.proyecto}-{len(_TICKETS_SIMULADOS) + 1}"
        if entrada.accion == "registrar_duplicado":
            _TICKETS_SIMULADOS.append({
                "clave": nueva_clave,
                "titulo": entrada.titulo,
                "sintoma": entrada.descripcion[:200],
                "componente": "general",
                "estatus": "Cerrada como duplicada",
                "prioridad": entrada.severidad,
            })
            return json.dumps(
                {
                    "ok": True,
                    "fuente": "jira_simulado",
                    "accion": "registrar_duplicado",
                    "clave": nueva_clave,
                    "ticket_original": entrada.ticket_existente,
                    "relacion": f"{nueva_clave} duplicates {entrada.ticket_existente}",
                    "transicion": "Cerrada como duplicada",
                    "justificacion_duplicado": entrada.justificacion_duplicado,
                    "mensaje": (
                        f"Ticket {nueva_clave} creado, relacionado como duplicado de {entrada.ticket_existente} "
                        f"y cerrado como duplicado (simulado; {entrada.ticket_existente} permanece abierto)."
                    ),
                },
                ensure_ascii=False,
            )
        _TICKETS_SIMULADOS.append({
            "clave": nueva_clave,
            "titulo": entrada.titulo,
            "sintoma": entrada.descripcion[:200],
            "componente": "general",
            "estatus": "Abierta",
            "prioridad": entrada.severidad,
        })
        return json.dumps(
            {
                "ok": True,
                "fuente": "jira_simulado",
                "accion": "crear",
                "clave": nueva_clave,
                "mensaje": f"Ticket {nueva_clave} creado en {entrada.proyecto} (simulado).",
            },
            ensure_ascii=False,
        )

    mapa_prioridad = {"Bloqueante": "Highest", "Mayor": "High", "Menor": "Medium", "Trivial": "Low"}
    additional_fields: dict[str, Any] = {
        "priority": {"name": mapa_prioridad[entrada.severidad]},
        "customfield_10049": {"value": entrada.severidad},           # Severidad
        "customfield_10055": {"value": entrada.sistema_operativo},   # Sistema Operativo
        "customfield_10047": {"value": entrada.frecuencia},          # Frecuencia
        "customfield_10048": entrada.urgencia,                       # Urgencia (numérico)
        "customfield_10058": entrada.resultado_obtenido[:255],       # Resultado obtenido
        "customfield_10051": entrada.pasos_reproduccion,             # Pasos de reproduccion
    }
    if entrada.accion == "registrar_duplicado":
        texto_justif = entrada.justificacion_duplicado.strip() or (
            f"Marcado por MaintenAgent como duplicado de {entrada.ticket_existente} "
            f"al presentar el mismo fallo y pasos de reproducción."
        )
        additional_fields["customfield_10046"] = texto_justif        # Justificación de duplicado

    args_crear = {
        "projectKey": entrada.proyecto,
        "issueTypeName": entrada.tipo_issue,
        "summary": entrada.titulo,
        "description": entrada.descripcion,
        "contentFormat": "markdown",
        "additional_fields": additional_fields,
    }
    try:
        if entrada.accion == "registrar_duplicado":
            res_dup = _ejecutar_async(
                _crear_y_vincular_duplicado_async(args_crear, entrada.ticket_existente)
            )
            return json.dumps(res_dup, ensure_ascii=False)

        # Creación de issue nuevo en Jira (tipo 'Error')
        herramienta, salida = _invocar_mcp_con_reintento(
            ["createJiraIssue", "jira_create_issue"],
            args_crear,
            reintentos=1,
        )

        clave = ""
        try:
            parsed = json.loads(salida)
            clave = parsed.get("key") or parsed.get("id") or ""
        except json.JSONDecodeError:
            pass
        return json.dumps(
            {"ok": True, "fuente": f"atlassian_mcp:{herramienta}", "accion": "crear",
             "clave": clave or f"{entrada.proyecto}-?", "prioridad_sugerida": mapa_prioridad[entrada.severidad],
             "detalle": salida[:400]},
            ensure_ascii=False,
        )
    except BaseException as e:
        while isinstance(e, BaseExceptionGroup) and e.exceptions:
            e = e.exceptions[0]
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)


# ==================== Prueba de conexión (CLI / Diagnóstico) ====================

def probar_conexion_jira() -> dict[str, Any]:
    """Verifica conexión al servidor MCP en línea de Atlassian, lista herramientas y sitios."""
    if _es_simulado():
        return {"modo": "simulado", "ok": True, "mensaje": "JIRA_MODO_SIMULADO=true (no se conectó al MCP remoto)."}

    async def _diag():
        cliente = MultiServerMCPClient(obtener_config_mcp())
        async with cliente.session("jira") as session:
            lista = await session.list_tools()
            nombres = [t.name for t in lista.tools]
            sitios = []
            if "getAccessibleAtlassianResources" in nombres:
                res = await session.call_tool("getAccessibleAtlassianResources", {})
                try:
                    sitios = json.loads(_extraer_texto_mcp(res))
                except json.JSONDecodeError:
                    sitios = [_extraer_texto_mcp(res)[:200]]
            return {"modo": "atlassian_mcp_remoto", "ok": True, "total_herramientas": len(nombres),
                    "herramientas_jira": [n for n in nombres if "jira" in n.lower() or "issue" in n.lower()][:15],
                    "sitios": sitios}

    return _ejecutar_async(asyncio.wait_for(_diag(), timeout=90.0))
