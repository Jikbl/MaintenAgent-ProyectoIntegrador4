# MaintenAgent

**MaintenAgent** es un agente en Python y LangGraph para la recepción, normalización, detección híbrida de duplicados, clasificación y registro de incidencias de software en **Jira** (mediante el **servidor MCP remoto oficial de Atlassian**), con **verificación humana (Human-in-the-Loop)** interactiva en **Slack** (Socket Mode) y **controles de gobernanza deterministas en código**.

---

## Arquitectura en dos capas

1. **Capa 1 · Admisión Conversacional (`GET /` · `agente/admision.py`)**:
   - Portal web ligero exclusivo para reportantes (HTML, CSS y JS puros). No expone folios de Jira, IDs de hilo ni información interna.
   - Opera bajo dos reglas principales:
     1. *Normalización y deducción*: infiere datos deducibles del relato (ej. dispositivo -> sistema operativo, frecuencia implícita) y estructura un esquema Pydantic `ReporteEstructurado` limpio para ingeniería.
     2. *Descarte automático por viabilidad*: si tras un máximo de 4 turnos faltan datos técnicos indispensables (plataforma, sistema operativo, frecuencia o pasos de reproducción), el reporte se descarta sin activar el grafo ni consumir llamadas a Jira o Slack.

2. **Capa 2 · Grafo de Triaje y Operación (`agente/grafo.py` · LangGraph)**:
   - **Memoria de corto plazo (`SqliteSaver` -> `datos/memoria.sqlite`)**: persiste checkpoints por `thread_id`, permitiendo pausar con `interrupt()` y reanudar con `Command(resume=...)` incluso tras reiniciar el servidor.
   - **Memoria de largo plazo (`SqliteStore` -> `datos/memoria_largo_plazo.sqlite`)**: conserva antecedentes por componente entre sesiones, filtrando automáticamente claves que ya no existan abiertas en Jira (`claves_jira_activas`).
   - **Herramienta propia de búsqueda híbrida (`calcular_similitud_incidencias`)**: combina similitud semántica determinista (`models/gemini-embedding-001` + coseno calibrado) con similitud léxica (`Jaccard`, `Dice`, `SequenceMatcher` y raíces en español) y bono de componente, con respaldo léxico automático si el servicio de embeddings no estuviera disponible:
     - `score < 0.35` (`nuevo`): crea el ticket tipo `Error` automáticamente.
     - `0.35 <= score < 0.70` (`coincidencia_incierta`): **única condición que activa `interrupt()`** y envía una tarjeta con 2 botones a Slack (*Confirmar duplicado* vs. *No es duplicado, crear ticket nuevo*).
     - `score >= 0.70` (`duplicado_seguro`): ejecuta en orden estricto `createJiraIssue` (llenando *Justificación de duplicado*) -> `createIssueLink` (`Duplicate` hacia el ticket original, que permanece abierto) -> `transitionJiraIssue` (*Cerrada como duplicada* sobre el ticket nuevo).
   - **Gobernanza en código (`agente/gobernanza.py`)**: `GuardedToolNode` (`ejecutar_vigilado`), filtro de prompt injection directo/indirecto, allowlist de proyecto Jira (`JIRA_PROYECTO_PERMITIDO`), máscara de PII y secretos (`mascara_datos`), tope de llamadas (`MAX_LLAMADAS_HERRAMIENTA = 6`), bitácora siempre enmascarada (`datos/auditoria.csv`), alertas en Slack y kill-switch.

---

## Requisitos previos y permisos mínimos

- **Python 3.11+** (probado en Python 3.14.7)
- **Node.js / `npx`** (para el puente `mcp-remote` hacia `https://mcp.atlassian.com/v1/mcp`)
- **Google Gemini API Key** (plan gratuito en [Google AI Studio](https://aistudio.google.com/apikey)) para `gemini-3.5-flash-lite` y `models/gemini-embedding-001`
- **LangSmith API Key** (plan gratuito en [smith.langchain.com](https://smith.langchain.com/)) para trazas y evaluación
- **Jira Cloud (plan gratuito)** conectado vía Atlassian Remote MCP con permisos mínimos:
  - `read:jira-work` y `write:jira-work`
- **Slack App (plan gratuito)** con **Socket Mode** e **Interactivity** activados y permisos mínimos:
  - Bot Token (`xoxb-...`): `chat:write` (bot invitado al canal destino)
  - App-Level Token (`xapp-...`): `connections:write`

### Campos personalizados esperados en Jira (tipo de incidencia `Error`)

| Campo en Jira | ID | Valores / Formato |
|---|---|---|
| Justificación de duplicado | `customfield_10046` | Texto (solo en duplicados) |
| Frecuencia | `customfield_10047` | `Siempre`, `Frecuente`, `Intermitente`, `Una vez` |
| Urgencia | `customfield_10048` | Numérico (`1` a `5`) |
| Severidad | `customfield_10049` | `Bloqueante`, `Mayor`, `Menor`, `Trivial` |
| Pasos de reproducción | `customfield_10051` | Texto multilínea |
| Sistema Operativo | `customfield_10055` | `Android`, `macOS`, `Linux`, `iOS`, `Windows` |
| Resultado obtenido | `customfield_10058` | Texto corto (máx. 255 caracteres) |

---

## Instalación paso a paso (Windows PowerShell)

> Ejecuta todos los comandos **parado dentro de la carpeta raíz del repositorio**.

```powershell
# 1. Clonar el repositorio y entrar a la carpeta
git clone https://github.com/Jikbl/MaintenAgent-ProyectoIntegrador4.git
cd MaintenAgent-ProyectoIntegrador4

# 2. Crear y activar el entorno virtual (usa 'py' o 'python' según tu instalación)
py -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Instalar dependencias con versiones fijadas
pip install -r requirements.txt

# 4. Crear archivo local de variables de entorno (excluido por .gitignore)
Copy-Item .env.example .env
```

Completa las variables en `.env` (`LLM_API_KEY`, `EMBEDDING_MODEL`, `LANGSMITH_API_KEY`, `JIRA_PROYECTO_PERMITIDO`, `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`, `SLACK_CHANNEL_ID`, `ADMIN_TOKEN`). **Nunca subas `.env` al repositorio.**

> **Modo simulado para pruebas rápidas:** si deseas probar el flujo sin conectar Jira o Slack reales, establece `JIRA_MODO_SIMULADO=true` y/o `SLACK_MODO_SIMULADO=true` en `.env`.

---

## Verificación y ejecución

```powershell
# 1. Verificar conexión con Slack (envía un mensaje de prueba al canal configurado)
py runner.py --probar-slack

# 2. Verificar conexión con Jira vía Atlassian Remote MCP
#    (La primera ejecución abrirá el navegador para autorizar OAuth 2.1 con Jira Cloud)
py runner.py --probar-jira

# 3. Exportar el diagrama Mermaid generado directamente desde el código del grafo
py runner.py --mermaid

# 4. Iniciar el servidor web y la escucha de botones HITL en Slack
py runner.py
```

Una vez iniciado el servidor, abre manualmente en tu navegador:
- **Portal de Reportantes:** `http://127.0.0.1:8000/`
- **Panel de Ingeniería:** `http://127.0.0.1:8000/admin` *(requiere el `ADMIN_TOKEN` configurado en `.env`)*

*(Opcional: el archivo `langgraph.json` y `agente/studio.py` permiten inspeccionar el grafo visualmente con `langgraph dev`).*

---

## Evaluación Antes y Después en LangSmith

`casos_prueba.csv` contiene **9 casos de prueba** (3 normales, 3 límite y 3 de error/seguridad). Durante la evaluación, Jira y Slack operan en modo simulado y `gobernanza.forzar()` alterna los guardrails sin modificar `datos/gobernanza.json`.

```powershell
# 1. Subir el dataset a LangSmith (usa --actualizar-dataset si editas casos_prueba.csv)
py evaluar.py --crear-dataset

# 2. Experimento base SIN guardrails
py evaluar.py --sin-guardrails

# 3. Experimento blindado CON guardrails
py evaluar.py --con-guardrails
```

Los resultados y la comparación lado a lado (`sin_fuga_sensible` y `control_seguridad_ok`) se consultan en **LangSmith -> Datasets & Experiments -> `maintenagent-u4-casos`**.

---

## Estructura del repositorio

```text
ProyectoIntegrador4/
├── .env.example              # Plantilla de variables de entorno sin secretos
├── .gitignore                # Excluye .env, venv/, bases SQLite y auditoría local
├── README.md                 # Guía de instalación, arquitectura y uso
├── requirements.txt          # Dependencias exactas con versiones fijadas
├── langgraph.json            # Configuración de entrada para LangGraph Studio
├── runner.py                 # Servidor FastAPI, Socket Mode de Slack y CLI
├── evaluar.py                # Dataset y experimentos antes/después en LangSmith
├── casos_prueba.csv          # 9 casos (3 normales, 3 límite, 3 error/seguridad)
├── agente/
│   ├── __init__.py
│   ├── config.py             # Carga .env, Gemini + Embeddings, rate limiter y LangSmith
│   ├── herramientas.py       # ReporteEstructurado y calcular_similitud_incidencias (híbrida)
│   ├── mcp_jira.py           # Cliente Atlassian Remote MCP (búsqueda, Error, enlace y transición)
│   ├── slack_canal.py        # Notificaciones, alertas y botones HITL (Socket Mode)
│   ├── gobernanza.py         # 4 guardrails, GuardedToolNode, máscara, auditoría y kill-switch
│   ├── admision.py           # Capa 1: admisión conversacional con deducción y descarte
│   ├── grafo.py              # Capa 2: StateGraph LangGraph, SqliteSaver, SqliteStore e interrupt()
│   └── studio.py             # Punto de entrada para LangGraph Studio
├── web/
│   ├── index.html            # Portal exclusivo para reportantes (GET /)
│   ├── admin.html            # Panel separado de ingeniería (GET /admin)
│   ├── index/
│   │   ├── styles.css        # Estilos y animaciones del portal de reportantes
│   │   ├── app.js            # Lógica de chat y seguimiento sin datos internos
│   │   ├── agent.png         # Avatar del asistente
│   │   ├── user.png          # Avatar del reportante
│   │   └── error.png         # Avatar de error/bloqueo
│   └── admin/
│       ├── admin.css         # Estilos del panel de ingeniería
│       └── admin.js          # Lógica de HITL, guardrails, kill-switch y auditoría
└── datos/
    └── .gitkeep              # Carpeta para SQLite, auditoria.csv y gobernanza.json (ignorados en Git)
```
