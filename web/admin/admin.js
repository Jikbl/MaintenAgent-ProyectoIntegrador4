const tokenInput = document.getElementById("token");
const avisoAuth = document.getElementById("aviso-auth");
const btnKill = document.getElementById("btn-kill");
let detenidoActual = false;

tokenInput.value = localStorage.getItem("mainten_admin_token") || "mainten-admin-2026";

function headersAuth() {
  return {
    "Content-Type": "application/json",
    "X-Admin-Token": tokenInput.value.trim(),
  };
}

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[m]));
}

async function cargar() {
  try {
    const res = await fetch("/api/admin/estado", { headers: headersAuth() });
    if (res.status === 401) {
      avisoAuth.textContent = "Token de administrador inválido. Ingresa el valor de ADMIN_TOKEN configurado en .env y presiona Conectar.";
      return;
    }
    avisoAuth.textContent = "";
    const d = await res.json();
    detenidoActual = !!d.gobernanza.detenido;

    document.getElementById("meta-bar").innerHTML = `
      <span class="pill">Modelo: ${esc(d.modelo)}</span>
      <span class="pill">Jira MCP: ${esc(d.proyecto_jira)}</span>
      <span class="pill ${d.slack_socket_mode ? "on" : "off"}">Slack HITL: ${d.slack_socket_mode ? "ON" : "OFF"}</span>
      <span class="pill ${d.langsmith_proyecto ? "on" : "off"}">LangSmith: ${esc(d.langsmith_proyecto || "OFF")}</span>
      <span class="pill ${detenidoActual ? "off" : "on"}">${detenidoActual ? "DETENIDO" : "OPERANDO"}</span>
    `;
    btnKill.textContent = detenidoActual ? "Reanudar Agente" : "Activar Kill-Switch";
    btnKill.className = detenidoActual ? "btn-ok" : "btn-err";

    // Aprobaciones HITL pendientes
    const hitlEl = document.getElementById("lista-hitl");
    if (!d.pendientes_hitl.length) {
      hitlEl.innerHTML = "<div class='subtexto'>No hay hilos pausados esperando verificación humana.</div>";
    } else {
      hitlEl.innerHTML = d.pendientes_hitl.map((h) => {
        const cand = h.pausa.candidato || {};
        const pct = cand.score != null ? Math.round(cand.score * 100) + "%" : "N/A";
        const clave = h.pausa.ticket_relacionado || cand.clave || "sin clave";
        return `
          <div class="item-hitl">
            <div><b>${esc(h.pausa.titulo)}</b> <code>${esc(h.thread_id)}</code></div>
            <div class="subtexto">Posible duplicado: <code>${esc(clave)}</code> (${esc(cand.titulo || "")}) · Similitud: <b>${pct}</b> (coincidencia incierta)</div>
            <div class="subtexto">${esc(h.pausa.justificacion)}</div>
            <div class="acciones">
              <button class="btn-ok" onclick="decidir('${esc(h.thread_id)}','confirmar_duplicado')">Confirmar duplicado de ${esc(clave)} (crear, enlazar y cerrar)</button>
              <button class="btn-primary" onclick="decidir('${esc(h.thread_id)}','crear_nuevo')">No es duplicado (crear ticket nuevo)</button>
            </div>
          </div>`;
      }).join("");
    }

    // Interruptores de guardrails
    const gEl = document.getElementById("lista-guardrails");
    gEl.innerHTML = Object.entries(d.nombres_guardrails).map(([k, nombre]) => {
      const on = !!d.gobernanza[k];
      const blq = d.conteo_bloqueos[k] || 0;
      return `
        <div class="fila-guard">
          <div>
            <b>${esc(nombre)}</b>
            <div class="subtexto">Clave: <code>${k}</code> · Bloqueos registrados: <b>${blq}</b></div>
          </div>
          <button class="${on ? "btn-ok" : "btn-ghost"}" onclick="toggleGuardrail('${k}', ${!on})">${on ? "ON" : "OFF"}</button>
        </div>`;
    }).join("");

    // Reportes recientes
    const rEl = document.getElementById("lista-reportes");
    if (!d.reportes.length) {
      rEl.innerHTML = "<div class='subtexto'>Aún no se han procesado reportes en esta sesión.</div>";
    } else {
      rEl.innerHTML = d.reportes.map((r) => `
        <div class="item-reporte">
          <div><b>${esc((r.reporte_normalizado || {}).titulo || "Sin título")}</b> · <code>${esc(r.thread_id)}</code> · Estatus: <b>${esc(r.estatus)}</b> ${r.clave_jira ? "· Jira: <code>" + esc(r.clave_jira) + "</code>" : ""}</div>
          <div class="subtexto">${(r.bitacora || []).map((b) => esc(b)).join("  |  ")}</div>
        </div>`).join("");
    }

    // Auditoría
    const tEl = document.getElementById("tabla-auditoria");
    tEl.innerHTML = d.auditoria.map((a) => `
      <tr>
        <td>${esc(a.hora)}</td>
        <td><code>${esc(a.origen)}</code></td>
        <td>${esc(a.evento)}</td>
        <td><code>${esc(a.guardrail)}</code></td>
        <td>${esc(a.detalle)}</td>
      </tr>`).join("") || "<tr><td colspan='5' class='subtexto'>Sin eventos registrados todavía.</td></tr>";
  } catch (_) {
    avisoAuth.textContent = "Error consultando el servidor.";
  }
}

async function toggleGuardrail(guardrail, valor) {
  await fetch("/api/admin/guardrails", {
    method: "POST",
    headers: headersAuth(),
    body: JSON.stringify({ guardrail, valor }),
  });
  cargar();
}

async function decidir(threadId, accion) {
  await fetch(`/api/admin/aprobaciones/${threadId}`, {
    method: "POST",
    headers: headersAuth(),
    body: JSON.stringify({ accion, quien: "Ingeniería (/admin)" }),
  });
  cargar();
}

btnKill.addEventListener("click", async () => {
  const ruta = detenidoActual ? "reanudar" : "alto";
  await fetch(`/api/admin/kill/${ruta}`, { method: "POST", headers: headersAuth() });
  cargar();
});

document.getElementById("btn-conectar").addEventListener("click", () => {
  localStorage.setItem("mainten_admin_token", tokenInput.value.trim());
  cargar();
});

document.getElementById("btn-mermaid").addEventListener("click", async () => {
  const r = await fetch("/api/admin/mermaid", { headers: headersAuth() });
  if (r.ok) {
    const d = await r.json();
    const pre = document.getElementById("mermaid-out");
    pre.textContent = d.mermaid;
    pre.style.display = "block";
  }
});

cargar();
setInterval(cargar, 4000);
