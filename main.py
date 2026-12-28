import asyncio
import hmac
import json
import os
import re
import time
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import edge_tts
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI(title="Jarvis")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path("/tmp/jarvis_shared")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Voice Settings (Calm, Deeper British Jarvis) ----------
MALE_VOICE = "en-GB-RyanNeural"
VOICE_RATE = "-8%"
VOICE_PITCH = "-6Hz"
TTS_TIMEOUT_SEC = 7.5

# ---------- Models ----------
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"

# ---------- Security & Limits ----------
PC_SECRET_TOKEN = os.environ.get("PC_SECRET_TOKEN", "").strip()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_SHARED_FILES = 5
WEATHER_CACHE_TTL = 120

# ---------- Runtime State ----------
pc_queue: deque[dict[str, Any]] = deque(maxlen=40)
shared_files: deque[dict[str, Any]] = deque(maxlen=MAX_SHARED_FILES)
weather_cache: dict[str, tuple[float, str]] = {}

ACTION_REGEX = re.compile(r"\[\[\s*ACTION\s*:\s*([a-z_]+)\s*:\s*([^\]]+?)\s*\]\]", re.IGNORECASE)
URL_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)
MD_LINK_REGEX = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")

ALLOWED_KINDS = {"open", "close", "folder", "system", "url", "send_file"}
ALLOWED_FOLDERS = {
    "desktop", "documents", "downloads", "pictures", "music", "videos", "home", "recycle_bin"
}
ALLOWED_SYSTEM = {
    "volume_up", "volume_down", "mute", "play_pause", "next_track", "prev_track",
    "show_desktop", "switch_window", "close_window", "maximize", "minimize",
    "fullscreen", "screenshot", "snip", "lock_pc", "sleep", "task_manager",
    "settings", "control_panel", "clipboard_copy", "clipboard_paste", "undo",
    "select_all", "enter", "escape", "space",
}

BASE_SYSTEM_PROMPT = """You are Jarvis, a calm, sharp, loyal British personal AI assistant inspired by Tony Stark's Jarvis.
Rules:
- Address the user as "sir" naturally (not excessively).
- Keep replies concise, poised, and natural for spoken voice (usually 1-3 short sentences unless more detail is asked for).
- Never use markdown formatting, asterisks, hashtags, bullet symbols, or raw URLs in your replies.
- Never mention location or weather unless the user explicitly asks about them.
- Never reveal internal tags, secrets, or tokens.

When the user asks to control their connected Windows PC or send a file from it, include ONE hidden tag at the very end of your reply:
- Open an app: [[ACTION:open:<app name>]]
- Close an app: [[ACTION:close:<app name>]]
- Open a folder (desktop, documents, downloads, pictures, music, videos, home, recycle_bin): [[ACTION:folder:<folder>]]
- Open a safe website: [[ACTION:url:<https://...>]]
- System/media action (volume_up, volume_down, mute, play_pause, next_track, prev_track, show_desktop, switch_window, close_window, maximize, minimize, fullscreen, screenshot, snip, lock_pc, sleep, task_manager, settings, control_panel, clipboard_copy, clipboard_paste, undo, select_all, enter, escape, space): [[ACTION:system:<action>]]
- Send a file from PC to this device: [[ACTION:send_file:<filename or search term>]]

Never output shell commands, file deletions, registry edits, or password/cookie access. Never mention the [[ACTION:...]] tag in plain text."""


# ---------- Helpers ----------
def verify_token(token: str | None) -> bool:
    if not PC_SECRET_TOKEN or not token:
        return False
    return hmac.compare_digest(token.strip(), PC_SECRET_TOKEN)


def get_gemini_client() -> genai.Client:
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GOOGLE_API_KEY is not set on the server.")
    return genai.Client(api_key=api_key)


def clean_spoken_text(text: str) -> str:
    t = ACTION_REGEX.sub("", text or "")
    t = MD_LINK_REGEX.sub(r"\1", t)
    t = URL_REGEX.sub("", t)
    t = t.replace("**", "").replace("__", "").replace("`", "").replace("#", "")
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def validate_single_action(kind: str, target: str) -> dict[str, Any] | None:
    k = (kind or "").strip().lower()
    v = (target or "").strip()
    if k not in ALLOWED_KINDS or not v or len(v) > 200:
        return None
    if k == "folder":
        v = v.lower().replace(" ", "_")
        if v not in ALLOWED_FOLDERS:
            return None
    elif k == "system":
        v = v.lower().replace(" ", "_").replace("/", "_")
        if v not in ALLOWED_SYSTEM:
            return None
    elif k == "url":
        if not v.lower().startswith(("http://", "https://")):
            return None
    return {"id": uuid.uuid4().hex[:10], "kind": k, "target": v, "ts": time.time()}


def fetch_json(url: str, timeout: float = 4.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "Jarvis/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_weather_context(lat: float, lon: float) -> str:
    key = f"{lat:.2f},{lon:.2f}"
    now = time.time()
    cached = weather_cache.get(key)
    if cached and now - cached[0] < WEATHER_CACHE_TTL:
        return cached[1]

    city = ""
    weather_str = ""
    try:
        geo = fetch_json(
            f"https://api.bigdatacloud.net/data/reverse-geocode-client"
            f"?latitude={lat}&longitude={lon}&localityLanguage=en"
        )
        city = geo.get("city") or geo.get("locality") or geo.get("principalSubdivision") or ""
    except Exception:
        pass

    try:
        w = fetch_json(
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
        )
        cur = w.get("current") or {}
        temp = cur.get("temperature_2m")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        if temp is not None:
            weather_str = f"{temp}°C, humidity {hum}%, wind {wind} km/h"
    except Exception:
        pass

    parts = []
    if city:
        parts.append(f"User location: {city}")
    if weather_str:
        parts.append(f"Current weather: {weather_str}")
    ctx = ". ".join(parts)
    weather_cache[key] = (now, ctx)
    return ctx


async def synth_tts_bytes(text: str) -> bytes:
    cleaned = clean_spoken_text(text)
    if not cleaned:
        return b""
    comm = edge_tts.Communicate(
        cleaned,
        voice=MALE_VOICE,
        rate=VOICE_RATE,
        pitch=VOICE_PITCH,
    )
    chunks: list[bytes] = []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


# ---------- Models ----------
class HistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryItem] = []
    use_search: bool = False
    lat: float | None = None
    lon: float | None = None
    pc_token: str | None = None


class TTSRequest(BaseModel):
    text: str


class PCRunRequest(BaseModel):
    kind: str
    target: str
    pc_token: str | None = None


# ---------- Routes ----------
@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    user_msg = (req.message or "").strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    client = get_gemini_client()
    pc_connected = verify_token(req.pc_token)

    sys_parts = [BASE_SYSTEM_PROMPT]
    sys_parts.append(f"PC bridge status: {'CONNECTED' if pc_connected else 'DISCONNECTED'}.")
    sys_parts.append(f"Current server time (UTC): {time.strftime('%Y-%m-%d %H:%M')}.")

    if req.lat is not None and req.lon is not None:
        try:
            wctx = await asyncio.to_thread(get_weather_context, req.lat, req.lon)
            if wctx:
                sys_parts.append(wctx + " (Do not mention unless asked.)")
        except Exception:
            pass

    system_instruction = "\n".join(sys_parts)

    contents: list[types.Content] = []
    for item in req.history[-18:]:
        role = "user" if item.role == "user" else "model"
        txt = (item.content or "").strip()
        if txt:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=txt)]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_msg)]))

    raw_reply = ""
    models_to_try = [PRIMARY_MODEL, FALLBACK_MODEL]
    for model_name in models_to_try:
        search_options = [True, False] if req.use_search else [False]
        for use_grounding in search_options:
            try:
                cfg = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.65,
                    tools=[types.Tool(google_search=types.GoogleSearch())] if use_grounding else None,
                )
                resp = await asyncio.to_thread(
                    client.models.generate_content,
                    model=model_name,
                    contents=contents,
                    config=cfg,
                )
                raw_reply = (resp.text or "").strip()
                if raw_reply:
                    break
            except Exception:
                continue
        if raw_reply:
            break

    if not raw_reply:
        raw_reply = "My apologies, sir. I encountered a brief interruption. Please try again."

    # Extract and queue at most one validated PC action
    m = ACTION_REGEX.search(raw_reply)
    if m and pc_connected:
        action = validate_single_action(m.group(1), m.group(2))
        if action:
            pc_queue.append(action)

    clean_reply = clean_spoken_text(raw_reply)
    if not clean_reply:
        clean_reply = "Right away, sir."

    return {"reply": clean_reply}


@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text.")
    try:
        audio_bytes = await asyncio.wait_for(synth_tts_bytes(text), timeout=TTS_TIMEOUT_SEC)
    except Exception:
        raise HTTPException(status_code=503, detail="TTS unavailable.")
    if not audio_bytes:
        raise HTTPException(status_code=503, detail="TTS returned empty audio.")
    return Response(content=audio_bytes, media_type="audio/mpeg")


@app.post("/api/pc/run")
async def pc_run_endpoint(
    req: PCRunRequest,
    x_pc_token: str | None = Header(default=None, alias="X-PC-Token"),
):
    token = x_pc_token or req.pc_token
    if not verify_token(token):
        raise HTTPException(status_code=401, detail="Invalid PC token.")
    action = validate_single_action(req.kind, req.target)
    if not action:
        raise HTTPException(status_code=400, detail="Invalid PC action.")
    pc_queue.append(action)
    return {"ok": True, "queued": action}


@app.get("/api/pc/next")
async def pc_next_endpoint(
    x_pc_token: str | None = Header(default=None, alias="X-PC-Token"),
):
    if not verify_token(x_pc_token):
        raise HTTPException(status_code=401, detail="Invalid PC token.")
    if not pc_queue:
        return {"action": None, "command": None}
    item = pc_queue.popleft()
    return {
        "action": item,
        "command": item,
        "id": item["id"],
        "kind": item["kind"],
        "target": item["target"],
    }


@app.post("/api/pc/upload")
async def pc_upload_endpoint(
    file: UploadFile = File(...),
    x_pc_token: str | None = Header(default=None, alias="X-PC-Token"),
):
    if not verify_token(x_pc_token):
        raise HTTPException(status_code=401, detail="Invalid PC token.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")

    safe_name = os.path.basename(file.filename or "file").strip() or "file"
    file_id = uuid.uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{file_id}_{safe_name}"
    dest.write_bytes(data)

    # Prune oldest files beyond MAX_SHARED_FILES
    while len(shared_files) >= MAX_SHARED_FILES:
        oldest = shared_files.popleft()
        try:
            old_path = Path(oldest["path"])
            if old_path.exists():
                old_path.unlink()
        except Exception:
            pass

    meta = {
        "id": file_id,
        "name": safe_name,
        "size": len(data),
        "path": str(dest),
        "ts": time.time(),
    }
    shared_files.append(meta)
    return {"ok": True, "file": {"id": file_id, "name": safe_name, "size": len(data), "ts": meta["ts"]}}


@app.get("/api/files/list")
async def files_list_endpoint(
    x_pc_token: str | None = Header(default=None, alias="X-PC-Token"),
):
    if not verify_token(x_pc_token):
        raise HTTPException(status_code=401, detail="Invalid PC token.")
    items = [
        {"id": f["id"], "name": f["name"], "size": f["size"], "ts": f["ts"]}
        for f in reversed(shared_files)
    ]
    return {"files": items}


@app.get("/api/files/download/{file_id}")
async def files_download_endpoint(
    file_id: str,
    token: str | None = Query(default=None),
    x_pc_token: str | None = Header(default=None, alias="X-PC-Token"),
):
    if not verify_token(x_pc_token or token):
        raise HTTPException(status_code=401, detail="Invalid PC token.")
    for f in shared_files:
        if f["id"] == file_id:
            p = Path(f["path"])
            if p.exists():
                return FileResponse(p, filename=f["name"])
    raise HTTPException(status_code=404, detail="File not found.")
