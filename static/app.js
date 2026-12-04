// Si el frontend se sirve desde otro dominio, cambie API_BASE (ej. "https://miapp.alwaysdata.net")
const API_BASE = "";

const form = document.getElementById("chat-form");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const box = document.getElementById("messages");

let sessionId = sessionStorage.getItem("session_id");
if (!sessionId) {
  sessionId = crypto.randomUUID();
  sessionStorage.setItem("session_id", sessionId);
}

function addMessage(text, who, link) {
  const div = document.createElement("div");
  div.className = `msg ${who}`;
  div.textContent = text;           // textContent evita inyección de HTML
  if (link) {
    div.appendChild(document.createElement("br"));
    const a = document.createElement("a");
    a.href = link;
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = link;
    div.appendChild(a);
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

addMessage(
  "Hola que tal, Soy tu asistente virtual y te ayudare a generar la ficha de servicio de joya. Para ello es necesario que me describas el servicio personalizado que necesita tu cliente. Debo tener en cuenta: " +
  "el código de cliente, teléfono, tipo de joya, material, modelo, cantidad, dimensión y fecha requerida. " +
  "(Opcionales: personalización y observaciones).",
  "bot"
);

async function send(text) {
  sendBtn.disabled = true;
  const typing = addMessage("Escribiendo…", "bot");
  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    typing.remove();
    addMessage(data.reply, "bot", data.link);
    if (data.link) {               // solicitud completada: nueva sesión
      sessionId = crypto.randomUUID();
      sessionStorage.setItem("session_id", sessionId);
    }
  } catch (err) {
    typing.remove();
    addMessage("No pude conectar con el servidor. Intente nuevamente.", "bot");
    console.error(err);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  addMessage(text, "user");
  input.value = "";
  send(text);
});

// Enter envía, Shift+Enter hace salto de línea
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});