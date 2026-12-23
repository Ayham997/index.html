import asyncio
import base64
import os
import re
from typing import Optional

import edge_tts
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types

app = FastAPI(title="Jarvis")

# Closest free OG Jarvis-style British male voice
MALE_VOICE = "en-GB-RyanNeural"
VOICE_RATE = "-4%"
VOICE_PITCH = "-3Hz"

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

SYSTEM_PROMPT = (
    "You are Jarvis, a calm, polite, sharp British-style AI assistant. "
    "Speak naturally and concisely (2 to 4 clear sentences unless asked for "
    "more detail). Avoid markdown symbols, bullet lists, or emojis so your "
    "replies sound smooth when spoken aloud. Never mention science fairs, "
    "exhibitions, or booths. Keep explanations accurate, engaging, and easy "
    "to follow."
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "index.html")


def get_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set in Render Environment Variables.")
    return genai.Client(api_key=api_key)


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#~>]+", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:900]


async def synthesize_male_speech_base64(text: str) -> Optional[str]:
    clean_text = clean_for_speech(text)
    if not clean_text:
        return None
    communicate = edge_tts.Communicate(
        clean_text,
        MALE_VOICE,
        rate=VOICE_RATE,
        pitch=VOICE_PITCH,
    )
    audio_chunks = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            audio_chunks.extend(chunk["data"])
    if not audio_chunks:
        return None
    return base64.b64encode(bytes(audio_chunks)).decode("utf-8")


def generate_with_fallback(
    client: genai.Client,
    contents: list,
    preferred_model: str = "",
) -> tuple[str, str]:
    models = []
    if preferred_model and preferred_model in MODEL_CANDIDATES:
        models.append(preferred_model)
    for m in MODEL_CANDIDATES:
        if m not in models:
            models.append(m)

    last_error = None
    for model_name in models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.6,
                        max_output_tokens=300,
                    ),
                )
                reply = (response.text or "").strip()
                if reply:
                    return reply, model_name
            except Exception as exc:
                last_error = exc
                err_str = str(exc).upper()
                retryable = any(
                    code in err_str
                    for code in ("503", "429", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
                )
                if not retryable:
                    break
                if attempt == 0:
                    continue
    raise RuntimeError(f"All Gemini models failed: {last_error}")


@app.get("/")
async def serve_index():
    return FileResponse(INDEX_FILE)


@app.post("/api/chat")
async def chat(
    prompt: str = Form(""),
    model: str = Form(""),
    voice_output: str = Form("true"),
    audio: Optional[UploadFile] = File(None),
):
    try:
        client = get_client()
        contents = []

        if audio is not None:
            audio_bytes = await audio.read()
            if audio_bytes:
                mime_type = audio.content_type or "audio/webm"
                contents.append(
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
                )

        user_text = (prompt or "").strip()
        if user_text:
            contents.append(user_text)
        elif not contents:
            return JSONResponse(
                {"error": "Please enter a question or speak into the microphone."},
                status_code=400,
            )

        reply, model_used = await asyncio.to_thread(
            generate_with_fallback, client, contents, model.strip()
        )

        audio_b64 = None
        if voice_output.lower() in ("true", "1", "yes", "on"):
            try:
                audio_b64 = await asyncio.wait_for(
                    synthesize_male_speech_base64(reply), timeout=5.0
                )
            except Exception:
                audio_b64 = None

        return JSONResponse(
            {
                "reply": reply,
                "audio_base64": audio_b64,
                "model_used": model_used,
                "voice": MALE_VOICE,
            }
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
