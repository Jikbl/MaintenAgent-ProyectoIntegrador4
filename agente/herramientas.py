"""Herramientas propias de MaintenAgent (búsqueda híbrida semántica + léxica determinista).

Principio de diseño:
  Combina similitud semántica (vectores deterministas de Google Gemini Embeddings + coseno
  calibrado) con similitud léxica determinista (Jaccard, Dice, SequenceMatcher y raíces en
  español) y bono de componente. Así detecta anglicismos/spanglish ('login' vs 'inicio de
  sesión') manteniendo un puntaje reproducible y auditable, con respaldo léxico automático
  si el servicio de embeddings no estuviera disponible.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from .config import crear_embeddings

STOPWORDS_ES_EN = {
    "de", "la", "el", "en", "y", "a", "los", "las", "del", "un", "una", "con", "por",
    "para", "que", "se", "al", "lo", "su", "es", "no", "si", "como", "mas", "pero",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "not", "error",
}

UMBRAL_DUPLICADO_SEGURO = 0.70
UMBRAL_COINCIDENCIA_INCIERTA = 0.35
PISO_COSENO_EMBEDDING = 0.62  # Piso base empírico de gemini-embedding-001 en textos del mismo dominio


def _coseno(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    da = math.sqrt(sum(x * x for x in a))
    db = math.sqrt(sum(y * y for y in b))
    return (num / (da * db)) if (da and db) else 0.0


def _scores_semanticos_batch(texto_nuevo: str, textos_previos: list[str]) -> list[float] | None:
    """Calcula en una sola llamada batch la similitud semántica normalizada (0.0–1.0) vía Gemini Embeddings.

    Regresa None si no hay llave o falla la red, permitiendo respaldo léxico automático.
    """
    if not textos_previos:
        return []
    try:
        emb = crear_embeddings()
        vectores = emb.embed_documents([texto_nuevo] + textos_previos)
        vec_nuevo = vectores[0]
        scores: list[float] = []
        for vec_prev in vectores[1:]:
            c = _coseno(vec_nuevo, vec_prev)
            calibrado = max(0.0, min(1.0, (c - PISO_COSENO_EMBEDDING) / (1.0 - PISO_COSENO_EMBEDDING)))
            scores.append(round(calibrado, 3))
        return scores
    except Exception:
        return None


def _normalizar_texto(texto: str) -> str:
    """Convierte a minúsculas, quita acentos y deja solo caracteres alfanuméricos."""
    sin_acentos = unicodedata.normalize("NFKD", texto or "").encode("ascii", "ignore").decode("ascii")
    limpio = re.sub(r"[^a-z0-9\s]", " ", sin_acentos.lower())
    return re.sub(r"\s+", " ", limpio).strip()


def _raiz_simple(palabra: str) -> str:
    """Normalización ligera de raíces en español para empatar variantes ('iniciar'/'inicio', 'fallo'/'falla')."""
    if len(palabra) <= 4:
        return palabra
    for sufijo in ("ando", "iendo", "acion", "icion", "miento", "ar", "er", "ir", "es", "os", "as", "io", "ia", "a", "o", "s"):
        if palabra.endswith(sufijo) and len(palabra) - len(sufijo) >= 4:
            return palabra[: -len(sufijo)]
    return palabra


def _tokens(texto: str) -> set[str]:
    return {
        _raiz_simple(t)
        for t in _normalizar_texto(texto).split()
        if len(t) >= 3 and t not in STOPWORDS_ES_EN
    }


class ReporteEstructurado(BaseModel):
    """Contrato oficial entre la capa conversacional de admisión (web) y el grafo de triaje.

    Usa exactamente los catálogos configurados en el proyecto de Jira (tipo 'Error'):
      - sistema_operativo: Android | macOS | Linux | iOS | Windows
      - frecuencia: Siempre | Frecuente | Intermitente | Una vez
      - sintoma_principal -> Resultado obtenido (customfield_10058)
      - pasos_reproduccion -> Pasos de reproduccion (customfield_10051)
    """
    titulo: str = Field(..., min_length=5, max_length=200, description="Título técnico claro y conciso")
    resumen_tecnico: str = Field(..., min_length=10, max_length=800, description="Resumen sin ruido ni texto irrelevante")
    sintoma_principal: str = Field(..., min_length=5, max_length=255, description="Resultado obtenido / fallo observable principal")
    plataforma: str = Field(..., min_length=2, max_length=80, description="Web, App Móvil, Desktop, API, etc.")
    sistema_operativo: Literal["Android", "macOS", "Linux", "iOS", "Windows"] = Field(
        ...,
        description="Sistema operativo exacto permitido en Jira: Android, macOS, Linux, iOS o Windows",
    )
    frecuencia: Literal["Siempre", "Frecuente", "Intermitente", "Una vez"] = Field(
        default="Siempre",
        description="Frecuencia exacta permitida en Jira: Siempre, Frecuente, Intermitente o Una vez",
    )
    componente: str = Field(default="general", min_length=2, max_length=80, description="Módulo o área probable")
    pasos_reproduccion: list[str] = Field(..., min_length=1, description="Pasos concretos para reproducir el fallo")
    palabras_clave: list[str] = Field(default_factory=list, description="Palabras clave técnicas")

    @field_validator("titulo", "resumen_tecnico", "sintoma_principal", "plataforma", "componente", mode="before")
    @classmethod
    def _limpiar_texto(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("sistema_operativo", mode="before")
    @classmethod
    def _normalizar_so(cls, v: Any) -> str:
        s = str(v or "").strip().lower()
        if any(k in s for k in ("android", "samsung", "pixel", "xiaomi", "motorola")):
            return "Android"
        if any(k in s for k in ("ios", "iphone", "ipad")):
            return "iOS"
        if any(k in s for k in ("mac", "osx", "os x", "macbook")):
            return "macOS"
        if any(k in s for k in ("win", "windows")):
            return "Windows"
        if any(k in s for k in ("linux", "ubuntu", "debian", "fedora", "arch")):
            return "Linux"
        return str(v or "").strip()

    @field_validator("frecuencia", mode="before")
    @classmethod
    def _normalizar_frecuencia(cls, v: Any) -> str:
        s = str(v or "").strip().lower()
        if not s:
            return "Siempre"
        if any(k in s for k in ("siempre", "todas", "cada vez", "constante", "always")):
            return "Siempre"
        if any(k in s for k in ("frecuente", "seguido", "casi siempre", "often", "muchas veces")):
            return "Frecuente"
        if any(k in s for k in ("intermitente", "a veces", "ocasional", "random", "aleatorio", "sometimes")):
            return "Intermitente"
        if any(k in s for k in ("una vez", "unica", "única", "primera vez", "once", "solo hoy")):
            return "Una vez"
        return str(v or "").strip()

    @field_validator("pasos_reproduccion", mode="before")
    @classmethod
    def _limpiar_pasos(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [p.strip() for p in v.splitlines() if p.strip()]
        if isinstance(v, list):
            return [str(p).strip() for p in v if str(p).strip()]
        return []


class IncidenciaPrevia(BaseModel):
    """Estructura validada de una incidencia histórica o proveniente de Jira."""
    clave: str = Field(..., min_length=1, max_length=40, description="Clave del ticket, ej. MANT-12")
    titulo: str = Field(..., min_length=2, max_length=250, description="Título o resumen corto")
    sintoma: str = Field(default="", max_length=600, description="Síntoma o descripción breve")
    componente: str = Field(default="general", max_length=80, description="Componente o módulo")

    @field_validator("clave", "titulo", "componente", mode="before")
    @classmethod
    def _limpiar_str(cls, v: Any) -> str:
        return str(v or "").strip()


class EntradaSimilitud(BaseModel):
    """Esquema de entrada validado para la herramienta propia calcular_similitud_incidencias."""
    titulo: str = Field(..., min_length=3, max_length=250, description="Título normalizado del reporte nuevo")
    sintoma: str = Field(..., min_length=3, max_length=800, description="Síntoma principal / resultado obtenido del reporte nuevo")
    pasos_reproduccion: list[str] = Field(
        default_factory=list,
        description="Pasos de reproducción del reporte nuevo (mejora drásticamente la detección de duplicados)",
    )
    componente: str = Field(default="general", max_length=80, description="Componente o área probable")
    palabras_clave: list[str] = Field(default_factory=list, description="Lista de palabras clave técnicas")
    incidencias_previas: list[IncidenciaPrevia] = Field(
        default_factory=list,
        description="Lista COMPLETA de incidencias abiertas devueltas por buscar_incidencias_jira y memoria histórica",
    )

    @field_validator("pasos_reproduccion", mode="before")
    @classmethod
    def _normalizar_pasos_sim(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [p.strip() for p in v.splitlines() if p.strip()]
        if isinstance(v, list):
            return [str(p).strip() for p in v if str(p).strip()]
        return []

    @field_validator("titulo", "sintoma", "componente", mode="before")
    @classmethod
    def _limpiar_campos(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("palabras_clave", mode="before")
    @classmethod
    def _normalizar_keywords(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return []

    @field_validator("incidencias_previas", mode="before")
    @classmethod
    def _parsear_previas(cls, v: Any) -> list[Any]:
        """Robusto ante entradas malformadas: acepta lista o JSON en string."""
        if v is None or v == "":
            return []
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError as e:
                raise ValueError(f"incidencias_previas debe ser una lista o JSON válido: {e}") from None
        if not isinstance(v, list):
            raise ValueError("incidencias_previas debe ser una lista de incidencias.")
        return v


def evaluar_similitud(entrada: EntradaSimilitud) -> dict:
    """Calcula de forma híbrida (semántica con Gemini Embeddings + léxica determinista) la
    similitud contra incidencias previas.

    Rangos de decisión:
      - score < 0.35         -> 'nuevo' (crear ticket automáticamente)
      - 0.35 <= score < 0.70 -> 'coincidencia_incierta' (requiere verificación humana en Slack)
      - score >= 0.70        -> 'duplicado_seguro' (crea ticket, lo enlaza como Duplicate al original y lo cierra)

    Fórmula híbrida determinista:
      - Con embeddings activos y componente específico:
          55% semántica (coseno calibrado) + 30% léxica (Jaccard/Dice/SequenceMatcher) + 15% bono componente
      - Con embeddings activos y componente 'general':
          65% semántica + 35% léxica
      - Respaldo léxico puro (si fallara la API de embeddings):
          55% Jaccard/Dice + 25% SequenceMatcher + 20% componente (o 68%/32% si es 'general')
    """
    texto_nuevo = f"{entrada.titulo}. {entrada.sintoma}. {' '.join(entrada.pasos_reproduccion)} {' '.join(entrada.palabras_clave)}".strip()
    tokens_nuevo = _tokens(texto_nuevo)
    norm_nuevo = _normalizar_texto(f"{entrada.titulo} {entrada.sintoma} {' '.join(entrada.pasos_reproduccion)}")
    titulo_nuevo = _normalizar_texto(entrada.titulo)
    comp_nuevo = _normalizar_texto(entrada.componente)

    textos_previos = [f"{p.titulo}. {p.sintoma}".strip() for p in entrada.incidencias_previas]
    scores_sem = _scores_semanticos_batch(texto_nuevo, textos_previos)
    modo = "hibrido_embeddings" if scores_sem is not None else "lexico_respaldo"

    candidatos = []
    for idx, prev in enumerate(entrada.incidencias_previas):
        texto_prev = textos_previos[idx]
        tokens_prev = _tokens(texto_prev)
        inter = len(tokens_nuevo & tokens_prev)
        union = len(tokens_nuevo | tokens_prev)
        jaccard = (inter / union) if union else 0.0
        dice = (2 * inter / (len(tokens_nuevo) + len(tokens_prev))) if (tokens_nuevo and tokens_prev) else 0.0
        sim_tokens = 0.40 * jaccard + 0.60 * dice

        norm_prev = _normalizar_texto(texto_prev)
        seq_titulo = SequenceMatcher(None, titulo_nuevo, _normalizar_texto(prev.titulo)).ratio()
        seq_cuerpo = SequenceMatcher(None, norm_nuevo, norm_prev).ratio()
        seq = max(seq_titulo, seq_cuerpo)
        score_lexico = round(0.68 * sim_tokens + 0.32 * seq, 3)

        comp_prev = _normalizar_texto(prev.componente)
        ambos_con_comp = bool(comp_nuevo and comp_prev and comp_nuevo != "general" and comp_prev != "general")
        bono_comp = 1.0 if (ambos_con_comp and comp_nuevo == comp_prev) else 0.0

        if scores_sem is not None:
            score_sem = scores_sem[idx]
            if ambos_con_comp:
                score = round(0.55 * score_sem + 0.30 * score_lexico + 0.15 * bono_comp, 3)
            else:
                score = round(0.65 * score_sem + 0.35 * score_lexico, 3)
        else:
            score_sem = None
            if ambos_con_comp:
                score = round(0.55 * sim_tokens + 0.25 * seq + 0.20 * bono_comp, 3)
            else:
                score = score_lexico

        if score >= UMBRAL_DUPLICADO_SEGURO:
            veredicto = "duplicado_seguro"
        elif score >= UMBRAL_COINCIDENCIA_INCIERTA:
            veredicto = "coincidencia_incierta"
        else:
            veredicto = "nuevo"

        if score >= UMBRAL_COINCIDENCIA_INCIERTA:
            candidatos.append({
                "clave": prev.clave,
                "titulo": prev.titulo,
                "componente": prev.componente,
                "score": score,
                "score_semantico": score_sem,
                "score_lexico": score_lexico,
                "veredicto": veredicto,
            })

    candidatos.sort(key=lambda x: -x["score"])
    estado_global = candidatos[0]["veredicto"] if candidatos else "nuevo"

    return {
        "modo_similitud": modo,
        "estado_similitud": estado_global,
        "umbrales": {
            "duplicado_seguro": UMBRAL_DUPLICADO_SEGURO,
            "coincidencia_incierta": UMBRAL_COINCIDENCIA_INCIERTA,
        },
        "candidatos": candidatos[:5],
    }


@tool("calcular_similitud_incidencias", args_schema=EntradaSimilitud)
def calcular_similitud_incidencias(
    titulo: str,
    sintoma: str,
    pasos_reproduccion: list[str] | None = None,
    componente: str = "general",
    palabras_clave: list[str] | None = None,
    incidencias_previas: list[dict] | None = None,
) -> str:
    """Calcula de forma determinista qué tan parecido es un reporte nuevo respecto a
    TODAS las incidencias abiertas previas (de Jira y de la memoria de largo plazo).

    INSTRUCCIONES IMPORTANTES:
    - Úsala SIEMPRE inmediatamente después de buscar_incidencias_jira.
    - Pasa TODAS las incidencias abiertas devueltas por buscar_incidencias_jira (sin omitir
      ninguna) conservando íntegros su 'clave', 'titulo' y 'sintoma', más la memoria histórica.
    - Incluye también 'pasos_reproduccion' del reporte nuevo exactamente como fueron reportados.
    - Criterios de clasificación determinista (NUNCA inventes ni alteres el puntaje):
        * 'nuevo' (score < 0.35): fallo distinto -> se crea un reporte nuevo.
        * 'coincidencia_incierta' (0.35 <= score < 0.70): similitud relevante sin certeza
          total -> SIEMPRE escala a verificación humana (preferible ante cualquier duda para
          no cerrar por error un fallo distinto).
        * 'duplicado_seguro' (score >= 0.70): coincidencia alta y clara en síntoma/título y
          pasos -> se crea el reporte, se justifica, se enlaza como Duplicate y se cierra.
    """
    entrada = EntradaSimilitud(
        titulo=titulo,
        sintoma=sintoma,
        pasos_reproduccion=pasos_reproduccion or [],
        componente=componente,
        palabras_clave=palabras_clave or [],
        incidencias_previas=incidencias_previas or [],
    )
    resultado = evaluar_similitud(entrada)
    return json.dumps(resultado, ensure_ascii=False, indent=2)
