"""
Chatbot de solicitud de joyas personalizadas.

Flujo:
1. El usuario escribe la solicitud en lenguaje natural.
2. Gemini extrae los campos (solo extrae, NO decide si está completo).
3. Python valida y decide qué campos faltan (determinista y confiable).
4. Si falta algo -> el bot pregunta. Si está completo -> arma el JSON,
   lo envía a la API de fichas y responde con el link.
"""
import html
import json
import os
import re
import uuid
from datetime import date, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).parent
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
FICHA_API_URL = os.getenv("FICHA_API_URL", "")  # API real que genera el link
FICHA_API_TOKEN = os.getenv("FICHA_API_TOKEN", "")
BASE_URL = os.getenv("BASE_URL", "http://192.168.100.14:8000")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ---------------------------------------------------------------- campos
REQUIRED = {
    "codigo_cliente": "el código de cliente",
    "telefono": "el teléfono o celular",
    "tipo_joya": "el tipo de joya (ej. anillos, candongas)",
    "material": "el material (ej. Plata 950, Oro 12k)",
    "modelo": "el modelo (ej. Solitario clásico, El Rey)",
    "cantidad": "la cantidad (ej. 2 unidades)",
    "dimension": "la dimensión según el tipo de joya (ej. talla 14)",
    "fecha_requerida": "la fecha requerida (ej. 15/11/2026)",
}
OPTIONAL = {
    "personalizacion": "Personalización (ej. grabado \"A & M\")",
    "observaciones": "Observaciones (ej. empaque para regalo)",
}
FIELDS = list(REQUIRED) + list(OPTIONAL)

# ---------------------------------------------------------------- estado
SESSIONS: dict[str, dict] = {}   # session_id -> {"data": {}, "history": []}
FICHAS: dict[str, dict] = {}     # fichas del mock local


def get_session(sid: str) -> dict:
    return SESSIONS.setdefault(sid, {"data": {}, "history": []})


# ---------------------------------------------------------------- Gemini
def build_system_prompt(known: dict) -> str:
    hoy = date.today().strftime("%d/%m/%Y")
    return f"""Eres un extractor de datos para pedidos de joyería personalizada.
Hoy es {hoy}. Extrae del mensaje del usuario (y del contexto previo) los campos
y responde SOLO con un objeto JSON con exactamente estas claves:
{json.dumps(FIELDS)}

Reglas:
- Si un dato no aparece de forma explícita, usa null. NUNCA inventes datos.
- codigo_cliente: identificador del cliente (ej. CLI-0025, 10234). No lo confundas con el teléfono.
- telefono: solo dígitos (puede incluir +51).
- tipo_joya: en plural o singular tal como lo dijo (anillos, candongas, cadena...).
- material: ej. "Plata 950", "Oro 12k". Si dice solo "plata", devuelve "Plata".
- cantidad: número entero.
- dimension: ej. "Talla 14", "45 cm", "Diámetro 8 mm".
- personalizacion: grabado, piedra, etc. (opcional).
- fecha_requerida: formato DD/MM/YYYY. Resuelve fechas relativas ("mañana") con la fecha de hoy.
- observaciones: indicaciones adicionales (opcional).
- Si el mensaje es una respuesta corta a una pregunta previa del asistente
  (ej. "14" tras preguntar la talla), asígnala al campo preguntado.
- Si el usuario corrige un dato, devuelve el valor corregido.

Datos ya registrados (puedes devolverlos tal cual o null si no cambian):
{json.dumps(known, ensure_ascii=False)}"""


def extract_fields(message: str, known: dict, history: list) -> dict:
    contexto = "\n".join(f"{h['role']}: {h['text']}" for h in history[-6:])
    contents = f"Conversación reciente:\n{contexto}\n\nMensaje actual del usuario:\n{message}"
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=build_system_prompt(known),
            response_mime_type="application/json",
            temperature=0,
        ),
    )
    data = json.loads(resp.text)
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------- validación
def merge_and_validate(known: dict, extracted: dict) -> list[str]:
    """Actualiza `known` con lo extraído. Devuelve lista de problemas de validación."""
    problems = []
    for k in FIELDS:
        v = extracted.get(k)
        if v is None or str(v).strip() == "":
            continue
        known[k] = str(v).strip()

    # teléfono
    if known.get("telefono"):
        digits = re.sub(r"\D", "", known["telefono"])
        if 7 <= len(digits) <= 15:
            known["telefono"] = digits
        else:
            problems.append("El teléfono no parece válido (debe tener entre 7 y 15 dígitos).")
            known.pop("telefono")

    # cantidad
    if known.get("cantidad"):
        m = re.search(r"\d+", known["cantidad"])
        if m and int(m.group()) >= 1:
            known["cantidad"] = int(m.group())
        else:
            problems.append("La cantidad debe ser un número mayor a 0.")
            known.pop("cantidad")

    # fecha
    if known.get("fecha_requerida"):
        try:
            f = datetime.strptime(known["fecha_requerida"], "%d/%m/%Y").date()
            if f < date.today():
                problems.append(
                    f"La fecha {known['fecha_requerida']} ya pasó. Indique una fecha igual o posterior a hoy."
                )
                known.pop("fecha_requerida")
        except ValueError:
            problems.append("No pude entender la fecha. Use el formato DD/MM/AAAA.")
            known.pop("fecha_requerida")

    return problems


def missing_fields(known: dict) -> list[str]:
    return [k for k in REQUIRED if not known.get(k)]


# ---------------------------------------------------------------- generación de link
def build_payload(known: dict) -> dict:
    return {
        "codigo_cliente": known["codigo_cliente"],
        "telefono": known["telefono"],
        "tipo_joya": known["tipo_joya"],
        "material": known["material"],
        "modelo": known["modelo"],
        "cantidad": known["cantidad"],
        "dimension": known["dimension"],
        "personalizacion": known.get("personalizacion"),
        "fecha_requerida": known["fecha_requerida"],
        "observaciones": known.get("observaciones"),
    }


def generate_link(payload: dict) -> str:
    """Llama a la API real si FICHA_API_URL está configurada; si no, usa el mock local."""
    if FICHA_API_URL:
        headers = {"Authorization": f"Bearer {FICHA_API_TOKEN}"} if FICHA_API_TOKEN else {}
        r = httpx.post(FICHA_API_URL, json=payload, headers=headers, timeout=20)
        r.raise_for_status()
        return r.json()["link"]  # ajustar a la respuesta de tu API
    ficha_id = uuid.uuid4().hex[:10]
    FICHAS[ficha_id] = payload
    return f"{BASE_URL}/ficha/{ficha_id}"


# ---------------------------------------------------------------- API
app = FastAPI(title="Chatbot Joyería - Servicio personalizado")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class ChatIn(BaseModel):
    session_id: str
    message: str


@app.post("/api/chat")
def chat(body: ChatIn):
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "Mensaje vacío")

    session = get_session(body.session_id)
    known = session["data"]
    session["history"].append({"role": "usuario", "text": message})

    try:
        extracted = extract_fields(message, known, session["history"])
    except Exception as e:  # error del modelo o JSON inválido
        print("Error Gemini:", e)
        return {"reply": "Tuve un problema procesando su solicitud. ¿Puede intentar de nuevo?",
                "complete": False}

    problems = merge_and_validate(known, extracted)
    missing = missing_fields(known)

    if missing:
        lines = problems + ["Para continuar, por favor especifique:"]
        lines += [f"• {REQUIRED[k]}" for k in missing]
        reply = "\n".join(lines)
        session["history"].append({"role": "asistente", "text": reply})
        return {"reply": reply, "complete": False, "missing": missing}

    payload = build_payload(known)
    try:
        link = generate_link(payload)
    except Exception as e:
        print("Error API fichas:", e)
        return {"reply": "Los datos están completos, pero no pude generar la ficha. Intente nuevamente.",
                "complete": True, "payload": payload}

    SESSIONS.pop(body.session_id, None)  # reinicia para una nueva solicitud
    return {
        "reply": "¡Listo! Su ficha de servicio fue generada:",
        "complete": True,
        "link": link,
        "payload": payload,
    }


# Ficha de ejemplo (mock). Reemplazar por su API real vía FICHA_API_URL.
@app.get("/ficha/{ficha_id}", response_class=HTMLResponse)
def ver_ficha(ficha_id: str):
    p = FICHAS.get(ficha_id)
    if not p:
        raise HTTPException(404, "Ficha no encontrada")
    filas = "".join(
        f"<tr><th>{html.escape(k.replace('_', ' ').capitalize())}</th>"
        f"<td>{html.escape(str(v)) if v is not None else '—'}</td></tr>"
        for k, v in p.items()
    )
    return f"""<!doctype html><html lang="es"><meta charset="utf-8">
<title>Ficha de servicio</title>
<style>body{{font-family:system-ui;max-width:560px;margin:40px auto;padding:0 16px}}
table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:8px;border-bottom:1px solid #ddd}}
th{{width:40%;color:#555}}</style>
<h1>Ficha de servicio personalizado</h1><table>{filas}</table></html>"""


app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")