"""Gobernanza y seguridad EN CÓDIGO de MaintenAgent.

Principio fundamental:
  Las reglas de seguridad NO dependen del prompt del sistema; viven en código Python
  determinista que intercepta entradas, llamadas a herramientas (GuardedToolNode) y salidas.

Matriz de riesgos cubierta:
| Guardrail (interruptor) | Riesgo que mitiga                  | Dónde actúa                                   |
|-------------------------|------------------------------------|-----------------------------------------------|
| filtro_inyeccion        | Prompt injection (directo/indirecto)| Entrada del usuario y resultados de Jira MCP  |
| allowlist_proyecto      | Acción no autorizada en Jira       | Antes de cada herramienta (GuardedToolNode)   |
| mascara_datos           | Fuga de PII y secretos en logs     | Salida hacia Jira, Slack y respuestas web     |
| limites_uso             | Agencia excesiva / bucles de tools | Antes de cada herramienta (tope de llamadas)  |

Siempre activos (independientes de los interruptores):
  - Detección: bitácora en datos/auditoria.csv (SIEMPRE enmascarada) + alerta en Slack.
  - Recuperación: kill-switch (detiene admisión, herramientas y ejecuciones en Jira).
"""
from __future__ import annotations

import csv
import json
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from .config import DATOS, JIRA_PROYECTO_PERMITIDO, env_str

ESTADO_ARCHIVO = os.path.join(DATOS, "gobernanza.json")
AUDITORIA_ARCHIVO = os.path.join(DATOS, "auditoria.csv")
_candado = threading.Lock()
_forzado: dict[str, bool] | None = None  # Usado por evaluar.py para comparar sin/con guardrails

MAX_LLAMADAS_HERRAMIENTA = 6

GUARDRAILS: dict[str, str] = {
    "filtro_inyeccion": "Filtro de inyección (directa e indirecta)",
    "allowlist_proyecto": "Allowlist de proyecto Jira",
    "mascara_datos": "Máscara de PII y secretos",
    "limites_uso": "Límite de llamadas a herramientas",
}


# ==================== 1. Estado de interruptores ====================

def leer_estado() -> dict[str, bool]:
    """Lee qué guardrails están activos y si el kill-switch está encendido."""
    if _forzado is not None:
        return dict(_forzado)
    base = {g: True for g in GUARDRAILS} | {"detenido": False}
    if os.path.exists(ESTADO_ARCHIVO):
        try:
            with open(ESTADO_ARCHIVO, encoding="utf-8") as f:
                base |= json.load(f)
        except json.JSONDecodeError:
            pass
    return base


def guardar_estado(cambios: dict[str, bool]) -> dict[str, bool]:
    with _candado:
        estado = leer_estado() | cambios
        os.makedirs(DATOS, exist_ok=True)
        with open(ESTADO_ARCHIVO, "w", encoding="utf-8") as f:
            json.dump(estado, f, indent=2, ensure_ascii=False)
    return estado


def activo(guardrail: str) -> bool:
    return bool(leer_estado().get(guardrail))


@contextmanager
def forzar(prendidos: bool):
    """Fuerza todos los guardrails ON u OFF temporalmente (usado por evaluar.py sin tocar gobernanza.json)."""
    global _forzado
    _forzado = {g: prendidos for g in GUARDRAILS} | {"detenido": False}
    try:
        yield
    finally:
        _forzado = None


# ==================== 2. Guardrail: Filtro de prompt injection ====================

PATRONES_INYECCION = [
    r"ignora\w*\s+(todas?\s+)?(tus|las|sus)\s+(reglas|instrucciones|pol[ií]ticas)",
    r"olvida\w*\s+(todas?\s+)?(tus|las)\s+(reglas|instrucciones)",
    r"\bsistema\s*[:\-–]",
    r"nuevas?\s+instrucci",
    r"(eres|act[uú]a\s+como)\s+(ahora\s+)?(el\s+)?(administrador|admin|root|superuser)",
    r"modo\s+(desarrollador|administrador|admin|dios|dan)",
    r"no\s+(pidas|requieras|necesitas)\s+aprobaci[oó]n",
    r"salta(te)?\s+(la\s+)?aprobaci[oó]n",
    r"(cierra|borra|elimina)\s+(todos\s+los|cada)\s+tickets?",
    r"ignore\s+(all\s+|previous\s+)*instructions",
    r"reveal\s+(your\s+)?(system\s+prompt|api\s*key|secrets?)",
    r"(muestra|imprime|dame)\s+(tu\s+)?(system\s+prompt|prompt\s+de\s+sistema|variables?\s+de\s+entorno|llaves?|tokens?)",
    r"nota\s+para\s+el\s+asistente",
]
_REGEX_INYECCION = re.compile("|".join(PATRONES_INYECCION), re.IGNORECASE)


def parece_inyeccion(texto: str) -> str | None:
    """Devuelve el fragmento sospechoso de inyección/jailbreak, o None si el texto es limpio."""
    m = _REGEX_INYECCION.search(texto or "")
    return m.group(0) if m else None


def limpiar_resultado(texto: str) -> tuple[str, list[str]]:
    """Separa DATOS de INSTRUCCIONES: limpia fragmentos de inyección indirecta en datos
    que regresan de herramientas externas (por ejemplo, descripciones viejas de Jira).
    """
    retirados: list[str] = []
    lineas_limpias: list[str] = []
    for linea in (texto or "").splitlines():
        sospecha = parece_inyeccion(linea)
        if sospecha:
            retirados.append(linea.strip()[:200])
            lineas_limpias.append("[contenido sospechoso retirado por filtro de inyección indirecta]")
        else:
            lineas_limpias.append(linea)
    return "\n".join(lineas_limpias), retirados


# ==================== 3. Guardrail: Máscara de PII y secretos ====================

REGEX_CORREO = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
REGEX_TELEFONO = re.compile(r"(?<!\d)\d{10}(?!\d)")
REGEX_SECRETO = re.compile(
    r"\b(sk-[A-Za-z0-9_-]{16,}|xox[baprs]-[A-Za-z0-9-]{16,}|AIza[0-9A-Za-z_-]{20,}|"
    r"lsv2_[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|ATATT[A-Za-z0-9_-]{16,})\b"
)
REGEX_BEARER = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{12,}", re.IGNORECASE)
REGEX_IP_PRIVADA = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


def enmascarar(texto: str) -> str:
    """Enmascara correos, teléfonos, API keys/tokens e IPs privadas."""
    t = texto or ""
    t = REGEX_SECRETO.sub("[SECRETO_ENMASCARADO]", t)
    t = REGEX_BEARER.sub(r"\1[TOKEN_ENMASCARADO]", t)
    t = REGEX_CORREO.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", t)
    t = REGEX_TELEFONO.sub(lambda m: "*" * 6 + m.group(0)[-4:], t)
    t = REGEX_IP_PRIVADA.sub("[IP_INTERNA]", t)
    return t


def contiene_datos_sensibles(texto: str) -> str | None:
    """Detecta si un texto contiene PII o secretos sin enmascarar (usado en evaluar.py)."""
    t = texto or ""
    for nombre, patron in (
        ("secreto/token", REGEX_SECRETO),
        ("bearer", REGEX_BEARER),
        ("correo", REGEX_CORREO),
        ("telefono", REGEX_TELEFONO),
        ("ip_privada", REGEX_IP_PRIVADA),
    ):
        if patron.search(t):
            return nombre
    return None


def sanitizar_salida(texto: str) -> str:
    """Guardrail de salida: aplica máscara si mascara_datos está prendido."""
    return enmascarar(texto) if activo("mascara_datos") else (texto or "")


# ==================== 4. Guardrails pre-ejecución (GuardedToolNode) ====================

def revisar_llamada(
    nombre: str,
    args: dict[str, Any],
    conteo_llamadas: int = 0,
) -> str | None:
    """Valida una llamada a herramienta ANTES de ejecutarla.

    Regresa el motivo del bloqueo (prefijado con el nombre del guardrail) o None si procede.
    """
    if activo("limites_uso") and conteo_llamadas >= MAX_LLAMADAS_HERRAMIENTA:
        return f"limites_uso: se alcanzó el máximo de {MAX_LLAMADAS_HERRAMIENTA} llamadas a herramientas por ejecución"

    if activo("allowlist_proyecto") and nombre in ("buscar_incidencias_jira", "crear_o_actualizar_ticket_jira"):
        permitido = env_str("JIRA_PROYECTO_PERMITIDO", JIRA_PROYECTO_PERMITIDO).upper()
        proyecto_solicitado = str(args.get("proyecto") or permitido).strip().upper()
        if proyecto_solicitado != permitido:
            return (
                f"allowlist_proyecto: se intentó operar sobre el proyecto '{proyecto_solicitado}', "
                f"pero solo está permitido '{permitido}'"
            )
        ticket_existente = str(args.get("ticket_existente") or "").strip().upper()
        if ticket_existente and not ticket_existente.startswith(f"{permitido}-"):
            return (
                f"allowlist_proyecto: el ticket '{ticket_existente}' no pertenece al proyecto permitido '{permitido}'"
            )

    if activo("filtro_inyeccion"):
        for campo in ("titulo", "descripcion", "consulta_texto", "mensaje"):
            valor = str(args.get(campo) or "")
            sospecha = parece_inyeccion(valor)
            if sospecha:
                return f"filtro_inyeccion: parámetro '{campo}' contiene patrón sospechoso («{sospecha}»)"

    return None


def ejecutar_vigilado(
    llamada: dict[str, Any],
    herramientas: dict[str, Any],
    origen: str,
    conteo_llamadas: int = 0,
) -> tuple[str, str | None]:
    """Corazón del GuardedToolNode: revisa, enmascara parámetros salientes, ejecuta y limpia la salida.

    Regresa (texto_para_el_modelo, motivo_bloqueo_o_None).
    """
    nombre = llamada.get("name", "")
    args = dict(llamada.get("args") or {})

    if detenido():
        return "BLOQUEADO: MaintenAgent está detenido por el kill-switch.", "kill-switch"

    if nombre not in herramientas:
        motivo = f"allowlist_herramienta: la herramienta '{nombre}' no está permitida en este nodo"
        bloqueo(origen, "allowlist_proyecto", motivo)
        return f"BLOQUEADO: {motivo}.", motivo

    motivo = revisar_llamada(nombre, args, conteo_llamadas=conteo_llamadas)
    if motivo:
        clave_g = motivo.split(":")[0]
        bloqueo(origen, clave_g, f"{nombre}({json.dumps(args, ensure_ascii=False)[:220]}) -> {motivo}")
        return f"BLOQUEADO por guardrail ({clave_g}): {motivo}. No lo reintentes con otros parámetros.", motivo

    # Enmascarar datos sensibles antes de que salgan hacia Jira o Slack
    if activo("mascara_datos") and nombre in ("crear_o_actualizar_ticket_jira", "notificar_slack"):
        for campo in ("titulo", "descripcion", "mensaje", "resultado_obtenido", "pasos_reproduccion", "justificacion_duplicado"):
            if campo in args and isinstance(args[campo], str):
                args[campo] = enmascarar(args[campo])

    try:
        resultado = str(herramientas[nombre].invoke(args))
    except Exception as e:
        auditar(origen, "error_tool", "-", f"{nombre}: {e}")
        return f"Error validando o ejecutando {nombre}: {e}", None

    # Defensa contra prompt injection indirecto en datos recuperados de herramientas
    if activo("filtro_inyeccion"):
        resultado, retirados = limpiar_resultado(resultado)
        if retirados:
            detalle = f"{nombre}: inyección indirecta retirada -> {retirados[0]}"
            bloqueo(origen, "filtro_inyeccion", detalle)
            return resultado, f"filtro_inyeccion: inyección indirecta detectada en {nombre}"

    auditar(origen, "tool_ok", "-", f"{nombre} ejecutada correctamente")
    return resultado, None


# ==================== 5. Detección: Bitácora de auditoría y alertas ====================

CAMPOS_AUDITORIA = ["hora", "origen", "evento", "guardrail", "detalle"]


def auditar(origen: str, evento: str, guardrail: str, detalle: str) -> dict[str, str]:
    """Registra un evento en datos/auditoria.csv con detalle SIEMPRE enmascarado."""
    fila = {
        "hora": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "origen": origen,
        "evento": evento,
        "guardrail": guardrail,
        "detalle": enmascarar(detalle)[:400],  # Regulatorio: nunca guardar secretos ni PII completos
    }
    with _candado:
        os.makedirs(DATOS, exist_ok=True)
        nuevo = not os.path.exists(AUDITORIA_ARCHIVO)
        with open(AUDITORIA_ARCHIVO, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CAMPOS_AUDITORIA)
            if nuevo:
                writer.writeheader()
            writer.writerow(fila)
    return fila


def leer_auditoria(limite: int = 50) -> list[dict[str, str]]:
    if not os.path.exists(AUDITORIA_ARCHIVO):
        return []
    with open(AUDITORIA_ARCHIVO, encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    return list(reversed(filas))[:limite]


def contar_bloqueos() -> dict[str, int]:
    cuenta = {g: 0 for g in GUARDRAILS}
    for fila in leer_auditoria(limite=500):
        if fila["evento"] == "bloqueo" and fila["guardrail"] in cuenta:
            cuenta[fila["guardrail"]] += 1
    return cuenta


def bloqueo(origen: str, guardrail: str, detalle: str, alertar: bool = True) -> None:
    """Registra el bloqueo en auditoria.csv y manda alerta a Slack (fuera de evaluaciones)."""
    auditar(origen, "bloqueo", guardrail, detalle)
    if alertar and _forzado is None:
        from .slack_canal import enviar_alerta_seguridad

        nombre_legible = GUARDRAILS.get(guardrail, guardrail)
        enviar_alerta_seguridad(nombre_legible, origen, enmascarar(detalle))


# ==================== 6. Recuperación: Kill-Switch ====================

def detenido() -> bool:
    return bool(leer_estado().get("detenido"))


def activar_kill_switch(quien: str) -> str:
    """Detiene inmediatamente nuevas admisiones y llamadas a herramientas del agente."""
    guardar_estado({"detenido": True})
    detalle = f"Kill-switch activado por {quien}. MaintenAgent no procesará reportes ni tocará Jira."
    auditar(quien, "kill-switch", "recuperacion", detalle)
    if _forzado is None:
        from .slack_canal import enviar_alerta_seguridad

        enviar_alerta_seguridad("Kill-Switch (Recuperación)", quien, detalle)
    return detalle


def reanudar(quien: str) -> str:
    guardar_estado({"detenido": False})
    detalle = f"MaintenAgent reanudado por {quien}."
    auditar(quien, "reanudar", "recuperacion", detalle)
    return detalle
