const messageContainer = document.getElementById("messages-container");
const messageForm = document.getElementById("message-form");
const messageInput = document.getElementById("message-input");
const btnEnviar = document.getElementById("btn-enviar");
const segEl = document.getElementById("zona-seguimiento");

const IMG_USER = "/static/index/user.png";
const IMG_AGENT = "/static/index/agent.png";
const IMG_ERROR = "/static/index/error.png";

let sessionId = "rep-" + Math.random().toString(36).slice(2, 10);
let hilosActivos = [];

function escapeHtml(str) {
  return String(str || "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[m]));
}

// Añade mensaje con avatar y animación fade-in-bottom
const addMessage = (message, role, imgSrc) => {
  const newMessage = document.createElement("div");
  const textElement = document.createElement("p");
  newMessage.className = `message ${role}`;

  const imgElement = document.createElement("img");
  imgElement.src = imgSrc;
  imgElement.alt = role;

  newMessage.appendChild(imgElement);
  textElement.innerText = message;
  newMessage.appendChild(textElement);
  messageContainer.appendChild(newMessage);

  const clearDiv = document.createElement("div");
  clearDiv.className = "clear";
  messageContainer.appendChild(clearDiv);
  messageContainer.scrollTop = messageContainer.scrollHeight;
};

function renderSeguimiento() {
  if (!hilosActivos.length) {
    segEl.innerHTML = "";
    return;
  }
  segEl.innerHTML = hilosActivos.map((s) => {
    const clase = s.estatus === "registrado" ? "ok" : (s.estatus === "en_revision" ? "warn" : "err");
    const etiqueta = s.estatus === "registrado"
      ? "Reporte registrado"
      : (s.estatus === "en_revision" ? "En revisión" : "No registrado");
    return `
      <div class="tarjeta-ticket">
        <h3>${escapeHtml(s.titulo)}</h3>
        <div class="meta">${escapeHtml(s.hora)}</div>
        <div>${escapeHtml(s.mensaje_publico)}</div>
        <span class="badge-estado ${clase}">${escapeHtml(etiqueta)}</span>
      </div>`;
  }).join("");
}

async function refrescarPendientes() {
  for (let i = 0; i < hilosActivos.length; i++) {
    if (hilosActivos[i].estatus !== "en_revision") continue;
    try {
      const r = await fetch(`/api/reporte/${hilosActivos[i].seguimiento_key}`);
      if (r.ok) {
        hilosActivos[i] = await r.json();
        renderSeguimiento();
      }
    } catch (_) {
      // Silencioso en sondeo periódico
    }
  }
}

setInterval(refrescarPendientes, 4000);

async function makePostRequest(msg) {
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, mensaje: msg }),
    });
    if (!response.ok) return null;
    return await response.json();
  } catch (error) {
    console.log("Error:", error);
    return null;
  }
}

const sendMessage = async (message) => {
  addMessage(message, "user", IMG_USER);
  btnEnviar.disabled = true;

  // Animación de carga original
  const loadingWrap = document.createElement("div");
  loadingWrap.className = "message loading-wrap";

  const loadingElement = document.createElement("div");
  loadingElement.className = "loading-animation";

  const loadingTextElement = document.createElement("p");
  loadingTextElement.className = "loading-text";
  loadingTextElement.innerText = "Analizando tu reporte... por favor espera";

  loadingWrap.appendChild(loadingElement);
  loadingWrap.appendChild(loadingTextElement);
  messageContainer.appendChild(loadingWrap);

  const clearLoad = document.createElement("div");
  clearLoad.className = "clear loading-clear";
  messageContainer.appendChild(clearLoad);
  messageContainer.scrollTop = messageContainer.scrollHeight;

  const data = await makePostRequest(message);

  loadingWrap.remove();
  clearLoad.remove();
  btnEnviar.disabled = false;

  if (!data) {
    addMessage("Error al conectar con el servidor. Verifica que runner.py esté activo.", "error", IMG_ERROR);
    return;
  }

  const textoResp = data.mensaje_usuario || "Recibido.";
  if (data.estado === "error" || data.estado === "bloqueado") {
    addMessage(textoResp, "error", IMG_ERROR);
  } else {
    addMessage(textoResp, "aibot", IMG_AGENT);
  }

  if (data.seguimiento) {
    hilosActivos.unshift(data.seguimiento);
    renderSeguimiento();
  }
  messageInput.focus();
};

function bienvenida() {
  messageContainer.innerHTML = "";
  addMessage(
    "Hola, soy MaintenAgent. Cuéntame el fallo técnico que encontraste (incluye plataforma, sistema operativo y pasos para reproducirlo).",
    "aibot",
    IMG_AGENT
  );
}

document.getElementById("btn-nuevo").addEventListener("click", async () => {
  await fetch("/api/chat/nuevo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, mensaje: "" }),
  });
  sessionId = "rep-" + Math.random().toString(36).slice(2, 10);
  bienvenida();
});

messageForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = messageInput.value.trim();
  if (message !== "" && !btnEnviar.disabled) {
    messageInput.value = "";
    sendMessage(message);
  }
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    messageForm.dispatchEvent(new Event("submit"));
  }
});

bienvenida();
