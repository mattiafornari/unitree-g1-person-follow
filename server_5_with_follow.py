"""
Server v3 derivato da server_2_with_follow: comandi semplici senza Ollama,
TTS opzionale richiesto dal bridge e log sintetici dei tempi.
Avvio sul PC: python3 server_3_with_follow.py (Python >= 3.9).
Le versioni precedenti restano disponibili come file separati.
"""
import os
import asyncio
import tempfile
import time
import json
import re
import whisper
import httpx
import edge_tts
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
import uvicorn

app = FastAPI()

print("Caricamento Whisper...")
stt_model = whisper.load_model("small")
print("Whisper pronto.")

# Prompt iniziale per Whisper: guida il riconoscimento verso il vocabolario robot
WHISPER_PROMPT = (
    "nomerobot. Comandi per il robot: cammina avanti, gira a destra, gira a sinistra, "
    "ruota, alzati, fermati, un metro, due metri, novanta gradi, "
    "seguimi, andiamo, vieni con me, cerca, cercami, guardati intorno, trova qualcuno, fermo."
)

SYSTEM_PROMPT = (
    "Sei l'assistente vocale di un robot umanoide Unitree G1. "
    "Rispondi in italiano, breve e conciso. "
    "Esegui subito senza chiedere conferma. "
    "Se l'utente non specifica una distanza, usa 1 metro. "
    "Se l'utente non specifica un angolo, usa 90 gradi. "
    "IMPORTANTE: gli angoli sono sempre in GRADI (90, 180, 360), MAI in radianti. "
    "'Ruota su te stesso' o 'giro completo' = 360 gradi. "
    "'Mezza rotazione' o 'gira indietro' = 180 gradi. "
    "Il robot può anche seguire una persona camminandole dietro (tool 'segui'), "
    "cercare una persona ruotando su se stesso per un tempo limitato (tool 'cerca'), "
    "oppure fermarsi e interrompere following/ricerca (tool 'fermo')."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "walk_forward",
            "description": (
                "Fai camminare il robot in avanti. "
                "Usa quando l'utente dice: cammina, vai avanti, fai un passo, muoviti."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "distance_m": {
                        "type": "number",
                        "description": "Distanza in metri. 1 passo = 0.5m. Default: 1.0"
                    }
                },
                "required": ["distance_m"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "turn",
            "description": (
                "Gira/ruota il robot sul posto. "
                "Usa quando l'utente dice: gira, ruota, volta, girare, "
                "gira a destra, gira a sinistra, gira su te stesso. "
                "Positivo = destra, negativo = sinistra. "
                "Angoli in GRADI: 90=quarto giro, 180=mezzo giro, 360=giro completo. "
                "'Su te stesso' o 'giro completo' = 360."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "angle_deg": {
                        "type": "number",
                        "description": "Angolo in gradi. Positivo=destra, negativo=sinistra. Default: 90"
                    }
                },
                "required": ["angle_deg"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "stand_up",
            "description": (
                "Alza il robot in piedi dalla posizione accosciata. "
                "Usa SOLO quando l'utente dice: alzati, in piedi, stand up. "
                "NON usare per girare o camminare."
            ),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "segui",
            "description": (
                "Fai iniziare al robot a seguire la persona che ha davanti, camminandole "
                "dietro a distanza di sicurezza, finché non viene detto 'fermo'. "
                "Usa SOLO quando l'utente dice: seguimi, andiamo, vieni con me, seguimi ovunque, segui. "
                "NON usare per camminare o girare senza riferimento a una persona."
            ),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "cerca",
            "description": (
                "Fai ruotare il robot su se stesso per cercare una persona da seguire, per "
                "un tempo limitato (si ferma da solo se trova qualcuno o allo scadere del tempo). "
                "Usa SOLO quando l'utente dice: cerca, cercami, cerca qualcuno, guardati intorno, "
                "trova qualcuno. NON usare per un semplice 'gira' senza riferimento a una persona "
                "da cercare (per quello usa il tool 'turn')."
            ),
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fermo",
            "description": (
                "Ferma immediatamente il robot: interrompe sia il following sia la ricerca "
                "in corso, e resta in attesa del prossimo comando. "
                "Usa quando l'utente dice: fermo, fermati, stop, basta."
            ),
            "parameters": {"type": "object", "properties": {}}
        }
    }
]


def parse_direct_action(text):
    """Solo frasi complete note: non converte sottostringhe o frasi negate."""
    phrase = " ".join(re.findall(r"\w+", text.lower()))
    phrase = re.sub(r"^(?:ehi )?nomerobot\b\s*", "", phrase)
    phrase = re.sub(r"^per favore\s+", "", phrase)
    phrase = re.sub(r"\s+per favore$", "", phrase)
    commands = {
        "segui": "segui", "seguimi": "segui", "vieni con me": "segui",
        "seguimi ovunque": "segui", "andiamo": "segui", "siediti": "siediti",
        "cerca": "cerca", "cercami": "cerca", "cerca qualcuno": "cerca",
        "cerca una persona": "cerca", "guardati intorno": "cerca", "trova qualcuno": "cerca",
        "fermo": "fermo", "fermati": "fermo", "stop": "fermo",
        "basta": "fermo", "arrestati": "fermo", "fermati subito": "fermo",
    }
    name = commands.get(phrase)
    return {"name": name, "params": {}} if name else None


REPLIES = {"siediti": "Richiesta di seduta inviata.", "segui": "Ti seguo.", "cerca": "Cerco una persona.", "fermo": "Arresto richiesto."}
stt_lock = asyncio.Lock()
audio_lock = asyncio.Lock()


async def interpret_text(text):
    direct = parse_direct_action(text)
    if direct:
        return direct, REPLIES[direct["name"]], "diretto"
    if not text.strip():
        return None, "Non ho sentito un comando.", "vuoto"
    async with httpx.AsyncClient(timeout=40.0) as client:
        response = await client.post("http://localhost:11434/api/chat", json={
            "model": "qwen2.5:7b-instruct-q4_K_M",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": text}],
            "tools": TOOLS, "stream": False,
        })
        response.raise_for_status()
    message = response.json().get("message", {})
    calls = message.get("tool_calls") or []
    if calls:
        function = calls[0]["function"]
        name = function["name"]
        if name not in {"segui", "cerca", "fermo", "walk_forward", "turn"}:
            return None, "Comando non supportato dal follower.", "llm"
        params = function.get("arguments", {})
        if isinstance(params, str):
            params = json.loads(params)
        if not isinstance(params, dict):
            raise ValueError("Parametri LLM non validi")
        return {"name": name, "params": params}, REPLIES.get(name, "Eseguo il comando."), "llm"
    # Il testo libero del modello non viene reinterpretato come ordine motorio.
    return None, message.get("content") or "Non ho capito.", "llm"


async def make_reply(text, synthesize):
    timings = {}
    start = time.monotonic()
    action, reply, route = await interpret_text(text)
    timings["interpretazione_s"] = round(time.monotonic() - start, 3)
    audio_url = None
    start = time.monotonic()
    if synthesize and (not action or action["name"] != "fermo"):
        async with audio_lock:
            try:
                communicate = edge_tts.Communicate(reply, "it-IT-ElsaNeural")
                await asyncio.wait_for(communicate.save("temp_output_v3.mp3"), timeout=3.0)
                audio_url = "/audio/output"
            except Exception as exc:
                print(f"[TTS] saltato: {type(exc).__name__}: {exc}")
    timings["tts_s"] = round(time.monotonic() - start, 3)
    return {"transcript": text, "reply": reply, "action": action,
            "audio_url": audio_url, "route": route, "timings": timings}


@app.post("/process")
async def process_audio(audio: UploadFile = File(...), synthesize: bool = True):
    started = time.monotonic()
    audio_bytes = await audio.read()
    print(f"[STT] audio ricevuto: {len(audio_bytes)} bytes")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
        temp.write(audio_bytes)
        path = temp.name
    try:
        async with stt_lock:
            # Non bloccare l'event loop; serializza l'accesso al modello Whisper.
            result = await asyncio.to_thread(stt_model.transcribe, path, language="it",
                                             initial_prompt=WHISPER_PROMPT,
                                             fp16=str(stt_model.device).startswith("cuda"))
        text = result["text"].strip()
    finally:
        os.remove(path)
    stt_seconds = time.monotonic() - started
    print(f"[STT] {stt_seconds:.2f}s: {text}")
    reply = await make_reply(text, synthesize)
    reply["timings"]["stt_s"] = round(stt_seconds, 3)
    reply["timings"]["totale_s"] = round(time.monotonic() - started, 3)
    print(f"[TEMPI] percorso={reply['route']} {reply['timings']}")
    return reply


@app.get("/audio/output")
async def get_audio():
    return FileResponse("temp_output_v3.mp3", media_type="audio/mpeg")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
