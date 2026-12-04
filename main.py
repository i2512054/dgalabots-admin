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
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")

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
LABELS = {
    "codigo_cliente": "Código de cliente",
    "telefono": "Teléfono o celular",
    "tipo_joya": "Tipo de joya",
    "material": "Material",
    "modelo": "Modelo",
    "cantidad": "Cantidad",
    "dimension": "Dimensión",
    "personalizacion": "Personalización",
    "fecha_requerida": "Fecha requerida",
    "observaciones": "Observaciones",
}

# Valores que el usuario puede escribir pero que NO cuentan como dato real
PLACEHOLDERS = {
    "", "no", "no se", "no sé", "n/a", "na", "ninguno", "ninguna", "-", "?",
    "null", "none", "desconocido", "por definir", "x",
}

# Ajuste este patrón al formato real de sus códigos de cliente (o defínalo en .env)
CODIGO_REGEX = re.compile(os.getenv("CODIGO_CLIENTE_REGEX", r"^[A-Za-z0-9\-_]{3,20}$"))


def merge_and_validate(known: dict, extracted: dict) -> dict[str, str]:
    """
    Actualiza `known` con lo extraído y valida cada campo.
    Devuelve {campo: mensaje_de_error}. Un campo inválido se elimina de `known`,
    por lo que volverá a figurar como faltante.
    """
    problems: dict[str, str] = {}

    for k in FIELDS:
        v = extracted.get(k)
        if v is None:
            continue
        v = str(v).strip()
        if v.lower() in PLACEHOLDERS:
            continue
        known[k] = v

    def reject(field: str, msg: str):
        problems[field] = msg
        known.pop(field, None)

    # código de cliente
    if known.get("codigo_cliente") and not CODIGO_REGEX.match(known["codigo_cliente"]):
        reject("codigo_cliente",
               "el código no es válido (use de 3 a 20 letras, números o guiones, sin espacios).")

    # teléfono (reglas Perú: celular de 9 dígitos que empieza con 9, o fijo de 7-8 dígitos)
    if known.get("telefono"):
        digits = re.sub(r"\D", "", known["telefono"])
        if len(digits) == 11 and digits.startswith("51"):
            digits = digits[2:]
        if len(digits) == 9 and digits.startswith("9") or len(digits) in (7, 8):
            known["telefono"] = digits
        else:
            reject("telefono",
                   "el teléfono no es válido (celular de 9 dígitos que empiece con 9, o fijo de 7 u 8 dígitos).")

    # campos de texto: mínimo 2 caracteres
    for k in ("tipo_joya", "material", "modelo", "dimension"):
        if known.get(k) and len(str(known[k])) < 2:
            reject(k, f"el valor indicado para {LABELS[k].lower()} no es válido.")

    # cantidad
    if known.get("cantidad"):
        m = re.search(r"\d+", str(known["cantidad"]))
        if m and 1 <= int(m.group()) <= 1000:
            known["cantidad"] = int(m.group())
        else:
            reject("cantidad", "la cantidad debe ser un número entero entre 1 y 1000.")

    # fecha
    if known.get("fecha_requerida"):
        try:
            f = datetime.strptime(known["fecha_requerida"], "%d/%m/%Y").date()
            if f < date.today():
                reject("fecha_requerida",
                       f"la fecha {known['fecha_requerida']} ya pasó. Indique una fecha igual o posterior a hoy.")
        except ValueError:
            reject("fecha_requerida", "no pude entender la fecha. Use el formato DD/MM/AAAA.")

    return problems


def missing_fields(known: dict) -> list[str]:
    return [k for k in REQUIRED if not known.get(k)]


def build_missing_reply(known: dict, missing: list[str], problems: dict[str, str]) -> tuple[str, dict]:
    """Arma el mensaje: un aviso explícito por cada campo obligatorio faltante o inválido."""
    errors = {}
    for k in missing:
        if k in problems:
            errors[k] = f"{LABELS[k]}: {problems[k]}"
        else:
            errors[k] = f"{LABELS[k]}: este campo es obligatorio. Por favor indique {REQUIRED[k]}."

    reply = "Faltan datos obligatorios para generar la ficha:\n"
    reply += "\n".join(f"❌ {msg}" for msg in errors.values())

    registrados = [f"✅ {LABELS[k]}: {known[k]}" for k in FIELDS if known.get(k)]
    if registrados:
        reply += "\n\nDatos registrados hasta ahora:\n" + "\n".join(registrados)
    return reply, errors


# ---------------------------------------------------------------- generación de link
def build_payload(known: dict) -> dict:
    return {
        "cod_customer": known["codigo_cliente"],
        "phone_number": known["telefono"],
        "jewelry_type": known["tipo_joya"],
        "material": known["material"],
        "model": known["modelo"],
        "quantity": known["cantidad"],
        "dimension": known["dimension"],
        "personalized": known.get("personalizacion"),
        "request_at": known["fecha_requerida"],
        "remarked": known.get("observaciones"),
    }


def generate_link(payload: dict) -> str:
    """Llama a la API real si FICHA_API_URL está configurada; si no, usa el mock local."""
    print("--------------------------------------------")
    print(payload);
    print("--------------------------------------------")
    if FICHA_API_URL:
        headers = {"Authorization": f"Bearer {FICHA_API_TOKEN}"} if FICHA_API_TOKEN else {}
        r = httpx.post(FICHA_API_URL, json=payload, headers=headers, timeout=20)
        r.raise_for_status()
        return r.json()["link"]  # ajustar a la respuesta de tu API
    ficha_id = uuid.uuid4().hex[:10]
    FICHAS[ficha_id] = payload
    #return f"{BASE_URL}/ficha/{ficha_id}"
    return r.json()["link"];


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
        reply, errors = build_missing_reply(known, missing, problems)
        session["history"].append({"role": "asistente", "text": reply})
        return {"reply": reply, "complete": False, "missing": missing, "errors": errors}

    payload = build_payload(known)
    try:
        link = generate_link(payload)
    except Exception as e:
        print("Error API fichas:", e)
        return {"reply": "Los datos están completos, pero no pude generar la ficha. Intente nuevamente.",
                "complete": True, "payload": payload}

    SESSIONS.pop(body.session_id, None)  # reinicia para una nueva solicitud
    return {
        "reply": "¡Listo! Su ficha de servicio fue generada con éxito, descargue o comparta el link de la ficha de servicio a su cliente:",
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
