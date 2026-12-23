import asyncio
import base64
import collections
import hmac
import json
import os
import re
import time
from typing import Optional

import edge_tts
from fastapi import FastAPI, File, Form, Header, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types

app = FastAPI(title="Jarvis")

MALE_VOICE = "en-GB-RyanNeural"
VOICE_RATE = "-4%"
VOICE_PITCH = "-3Hz"

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

ALLOWED_OPEN_APPS = {
    "discord",
    "unturned",
    "steam",
    "roblox",
    "tlauncher",
    "claude",
    "chrome",
    "ayham_edge",
    "edge",
    "whatsapp",
    "recycle_bin",
    "explorer",
    "store",
    "notepad",
    "calculator",
    "settings",
    "task_manager",
}

ALLOWED_CLOSE_APPS = {
    "discord",
    "unturned",
    "steam",
    "roblox",
    "tlauncher",
    "claude",
    "chrome",
    "edge",
    "whatsapp",
    "notepad",
    "calculator",
}

ALLOWED_SYSTEM_ACTIONS = {
    "volume_up",
    "volume_down",
    "mute",
    "play_pause",
    "lock_pc",
}

PENDING_COMMANDS = collections.deque(maxlen=20)
COMMAND_TTL_SECONDS = 60

BASE_SYSTEM_PROMPT = (
    "You are Jarvis, an advanced personal AI assistant inspired by the calm, "
    "sharp, polite British butler-engineer vibe. You assist the user every day "
    "with coding, research, problem-solving, planning, studying, and general "
    "questions. Be witty but concise and practical—give direct, intelligent "
    "answers without fluff. Use 'sir' occasionally when natural, never every "
    "sentence. Avoid excessive markdown symbols or emojis so replies sound "
    "clean when spoken aloud. Never mention science fairs, exhibitions, or booths."
)

PC_CONTROL_PROMPT = (
    "\n\nPC CONTROL IS ENABLED AND AUTHORIZED. When the user asks to open, launch, "
    "close, or control their Windows PC apps/system, confirm briefly in your reply "
    "and append EXACTLY ONE tag at the very end in one of these formats:\n"
    "- Open app: [[ACTION:open:<app>]] where <app> is one of: "
    + ", ".join(sorted(ALLOWED_OPEN_APPS))
    + "\n- Close app: [[ACTION:close:<app>]] where <app> is one of: "
    + ", ".join(sorted(ALLOWED_CLOSE_APPS))
    + "\n- System control: [[ACTION:system:<cmd>]] where <cmd> is one of: "
    + ", ".join(sorted(ALLOWED_SYSTEM_ACTIONS))
    + "\nOnly include an [[ACTION:...]] tag when the user explicitly asks to "
    "perform that PC action."
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "index.html")
ACTION_REGEX = re.compile(
    r"\[\s*\[\s*ACTION\s*:\s*(open|close|system)\s*:\s*([a-z0-9_]+)\s*\]\s*\]",
    re.IGNORECASE,
)


def get_client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set in Render Environment Variables.")
    return genai.Client(api_key=api_key)


def token_matches(provided: str) -> bool:
    expected = os.getenv("PC_SECRET_TOKEN", "").strip()
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided.strip(), expected)


def extract_and_validate_action(reply: str) -> tuple[str, Optional[dict]]:
    match = ACTION_REGEX.search(reply)
    cleaned_reply = ACTION_REGEX.sub("", reply).strip()
    if not match:
        return cleaned_reply, None

    kind = match.group(1).lower()
    target = match.group(2).lower()

    valid = (
        (kind == "open" and target in ALLOWED_OPEN_APPS)
        or (kind == "close" and target in ALLOWED_CLOSE_APPS)
        or (kind == "system" and target in ALLOWED_SYSTEM_ACTIONS)
    )
    if not valid:
        return cleaned_reply, None

    return cleaned_reply, {"kind": kind, "target": target, "ts": time.time()}


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " I've written the code on your screen. ", text)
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


def build_contents(history_json: str, user_text: str, audio_part: Optional[types.Part]) -> list:
    contents = []
    if history_json:
        try:
            raw_history = json.loads(history_json)
            if isinstance(raw_history, list):
                for turn in raw_history[-16:]:
                    role = turn.get("role", "user")
                    text = (turn.get("text") or "").strip()
                    if not text:
                        continue
                    gemini_role = "model" if role == "model" else "user"
                    contents.append(
                        types.Content(
                            role=gemini_role,
                            parts=[types.Part.from_text(text=text[:4000])],
                        )
                    )
        except Exception:
            pass

    current_parts = []
    if audio_part is not None:
        current_parts.append(audio_part)
    if user_text:
        current_parts.append(types.Part.from_text(text=user_text))

    if current_parts:
        contents.append(types.Content(role="user", parts=current_parts))
    return contents


def generate_with_fallback(
    client: genai.Client,
    contents: list,
    system_instruction: str,
    preferred_model: str = "",
) -> tuple[str, str, bool]:
    models = []
    if preferred_model and preferred_model in MODEL_CANDIDATES:
        models.append(preferred_model)
    for m in MODEL_CANDIDATES:
        if m not in models:
            models.append(m)

    last_error = None
    for model_name in models:
        for use_search in (True, False):
            for attempt in range(2):
                try:
                    config_kwargs = {
                        "system_instruction": system_instruction,
                        "temperature": 0.65,
                        "max_output_tokens": 800,
                    }
                    if use_search:
                        config_kwargs["tools"] = [
                            types.Tool(google_search=types.GoogleSearch())
                        ]
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    reply = (response.text or "").strip()
                    if reply:
                        return reply, model_name, use_search
                except Exception as exc:
                    last_error = exc
                    err_str = str(exc).upper()
                    if use_search and any(
                        tok in err_str
                        for tok in ("TOOL", "SEARCH", "GROUNDING", "INVALID_ARGUMENT", "NOT SUPPORTED")
                    ):
                        break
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


@app.get("/api/pc/next")
async def get_next_pc_command(x_pc_token: str = Header("")):
    if not token_matches(x_pc_token):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    now = time.time()
    while PENDING_COMMANDS:
        cmd = PENDING_COMMANDS.popleft()
        if now - cmd.get("ts", 0) <= COMMAND_TTL_SECONDS:
            return JSONResponse({"command": cmd})
    return JSONResponse({"command": None})


@app.post("/api/chat")
async def chat(
    prompt: str = Form(""),
    history: str = Form("[]"),
    local_time: str = Form(""),
    pc_token: str = Form(""),
    model: str = Form(""),
    voice_output: str = Form("true"),
    audio: Optional[UploadFile] = File(None),
):
    try:
        client = get_client()
        audio_part = None

        if audio is not None:
            audio_bytes = await audio.read()
            if audio_bytes:
                mime_type = audio.content_type or "audio/webm"
                audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)

        user_text = (prompt or "").strip()
        if not user_text and audio_part is None:
            return JSONResponse(
                {"error": "Please enter a question or speak into the microphone."},
                status_code=400,
            )

        pc_authorized = token_matches(pc_token)
        contents = build_contents(history, user_text, audio_part)
        system_instruction = BASE_SYSTEM_PROMPT
        if local_time.strip():
            system_instruction += f" The user's current local date and time is: {local_time.strip()}."
        if pc_authorized:
            system_instruction += PC_CONTROL_PROMPT

        raw_reply, model_used, used_search = await asyncio.to_thread(
            generate_with_fallback, client, contents, system_instruction, model.strip()
        )

        reply = raw_reply
        queued_action = None
        if pc_authorized:
            reply, action = extract_and_validate_action(raw_reply)
            if action:
                PENDING_COMMANDS.append(action)
                queued_action = {"kind": action["kind"], "target": action["target"]}
                print(f"[Jarvis] Queued PC action: {queued_action}", flush=True)
        else:
            reply = ACTION_REGEX.sub("", raw_reply).strip()

        audio_b64 = None
        if voice_output.lower() in ("true", "1", "yes", "on"):
            try:
                audio_b64 = await asyncio.wait_for(
                    synthesize_male_speech_base64(reply), timeout=7.5
                )
            except Exception:
                audio_b64 = None

        return JSONResponse(
            {
                "reply": reply,
                "audio_base64": audio_b64,
                "model_used": model_used,
                "used_search": used_search,
                "pc_action": queued_action,
                "voice": MALE_VOICE,
            }
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
