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
from typing import Any, Dict, List, Optional

import edge_tts
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from google import genai
from google.genai import types
from pydantic import BaseModel

app = FastAPI(title="Jarvis")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
PC_SECRET_TOKEN = os.getenv("PC_SECRET_TOKEN", "").strip()

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.8-flash"

MALE_VOICE = "en-GB-RyanNeural"
VOICE_RATE = "-4%"
VOICE_PITCH = "-3Hz"
TTS_TIMEOUT = 7.5

WEATHER_CACHE_TTL = 120
_weather_cache: Dict[str, Any] = {"ts": 0.0, "key": "", "summary": ""}

_pc_queue: deque = deque(maxlen=50)

SHARED_DIR = "/tmp/jarvis_shared"
os.makedirs(SHARED_DIR, exist_ok=True)
_shared_files: deque = deque(maxlen=5)
MAX_SHARED_BYTES = 20 * 1024 * 1024

ACTION_REGEX = re.compile(
    r"\[\[\s*ACTION\s*:\s*([a-zA-Z_]+)\s*:\s*([^\]]+?)\s*\]\]", re.IGNORECASE
)
URL_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)
MD_LINK_REGEX = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)", re.IGNORECASE)

ALLOWED_FOLDERS = {
    "desktop", "documents", "downloads", "pictures",
    "music", "videos", "home", "recycle_bin",
}

ALLOWED_SYSTEM = {
    "volume_up", "volume_down", "mute",
    "play_pause", "next_track", "prev_track",
    "show_desktop", "switch_window", "close_window",
    "maximize", "minimize", "fullscreen",
    "screenshot", "snip",
    "lock_pc", "sleep",
    "task_manager", "settings", "control_panel",
    "clipboard_copy", "clipboard_paste", "undo",
    "select_all", "enter", "escape", "space",
}

BASE_SYSTEM_PROMPT = """You are Jarvis, an advanced personal AI assistant inspired by Tony Stark's Jarvis.
Always address the user naturally as "sir" with calm British poise, concise wit, and zero fluff.
Never mention any science fair, exhibition, or school project.

PRIVACY & CHAT CLEANLINESS:
- You may receive the user's background location/weather below. Do NOT mention their city, location, or weather unless they explicitly ask about it.
- When executing a PC, website, or file-transfer action, reply with ONLY a short natural confirmation such as "Opening Discord for you, sir." or "Sending that file to your device now, sir."
- NEVER include URLs, hyperlinks, or raw [[ACTION:...]] text in your spoken/chat message—put action tags at the very end so the server strips them automatically.

PC CONTROL PROTOCOL (use ONLY when the user wants you to act on their PC):
Append one or more exact tags at the very end of your reply:
- Open ANY installed app: [[ACTION:open:<app_name>]]
- Close an app: [[ACTION:close:<app_name>]]
- Open a website / search: [[ACTION:url:https://...]]
- Open a folder: [[ACTION:folder:<folder_name>]]
  Allowed: desktop, documents, downloads, pictures, music, videos, home, recycle_bin
- Send a file from PC folders to the user's iPad/device: [[ACTION:send_file:<filename_or_keywords>]]
- System / media / window action: [[ACTION:system:<command>]]
  Allowed: volume_up, volume_down, mute, play_pause, next_track, prev_track, show_desktop, switch_window, close_window, maximize, minimize, fullscreen, screenshot, snip, lock_pc, sleep, task_manager, settings, control_panel, clipboard_copy, clipboard_paste, undo, select_all, enter, escape, space

Never pretend you can delete files, run raw PowerShell/CMD commands, or read passwords; politely decline those if asked.
"""


def get_genai_client() -> genai.Client:
    if not GOOGLE_API_KEY:
        raise HTTPException(status_code=500, detail="GOOGLE_API_KEY is not configured on Render.")
    return genai.Client(api_key=GOOGLE_API_KEY)


def is_safe_url(url: str) -> bool:
    u = url.strip()
    if not u or len(u) > 300:
        return False
    if any(ch in u for ch in ['"', "'", "`", ";", "|", "&", "\n", "\r", " ", "<", ">"]):
        return False
    parsed = urllib.parse.urlparse(u)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def is_safe_app_name(name: str) -> bool:
    return bool(re.match(r"^[a-zA-Z0-9 _\-\.]{1,48}$", name.strip()))


def is_safe_file_query(name: str) -> bool:
    q = name.strip()
    if not q or len(q) > 80:
        return False
    if ".." in q or "/" in q or "\\" in q:
        return False
    return bool(re.match(r"^[a-zA-Z0-9 _\-\.\(\)]+$", q))


def token_matches(provided: str) -> bool:
    if not PC_SECRET_TOKEN or not provided:
        return False
    return hmac.compare_digest(provided.strip(), PC_SECRET_TOKEN)


def validate_single_action(kind: str, target: str) -> Optional[Dict[str, str]]:
    k = (kind or "").strip().lower()
    t = (target or "").strip()
    if k == "open" and is_safe_app_name(t):
        return {"kind": "open", "target": t.lower()}
    if k == "close" and is_safe_app_name(t):
        return {"kind": "close", "target": t.lower()}
    if k == "url" and is_safe_url(t):
        return {"kind": "url", "target": t}
    if k == "folder" and t.lower() in ALLOWED_FOLDERS:
        return {"kind": "folder", "target": t.lower()}
    if k == "send_file" and is_safe_file_query(t):
        return {"kind": "send_file", "target": t}
    if k == "system" and t.lower() in ALLOWED_SYSTEM:
        return {"kind": "system", "target": t.lower()}
    return None


def fetch_weather_summary(lat: float, lon: float) -> str:
    key = f"{round(lat, 2)},{round(lon, 2)}"
    now = time.time()
    if _weather_cache["key"] == key and (now - _weather_cache["ts"]) < WEATHER_CACHE_TTL:
        return _weather_cache["summary"]

    city = ""
    try:
        geo_url = (
            f"https://api.bigdatacloud.net/data/reverse-geocode-client"
            f"?latitude={lat}&longitude={lon}&localityLanguage=en"
        )
        with urllib.request.urlopen(geo_url, timeout=4) as r:
            g = json.loads(r.read().decode("utf-8"))
            city = g.get("city") or g.get("locality") or g.get("principalSubdivision") or ""
    except Exception:
        pass

    temp_str = ""
    try:
        w_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,weather_code"
        )
        with urllib.request.urlopen(w_url, timeout=4) as r:
            w = json.loads(r.read().decode("utf-8")).get("current", {})
            if "temperature_2m" in w:
                temp_str = f"{w['temperature_2m']}°C, humidity {w.get('relative_humidity_2m', '?')}%"
    except Exception:
        pass

    parts = [p for p in [f"City: {city}" if city else "", f"Weather: {temp_str}" if temp_str else ""] if p]
    summary = " | ".join(parts)
    _weather_cache.update({"ts": now, "key": key, "summary": summary})
    return summary


def strip_urls_for_action_reply(text: str, has_action: bool) -> str:
    cleaned = MD_LINK_REGEX.sub(lambda m: m.group(1), text)
    if has_action:
        cleaned = URL_REGEX.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def extract_and_validate_actions(raw_text: str):
    actions = []
    for match in ACTION_REGEX.finditer(raw_text):
        act = validate_single_action(match.group(1), match.group(2))
        if act:
            actions.append(act)

    clean_text = ACTION_REGEX.sub("", raw_text).strip()
    clean_text = strip_urls_for_action_reply(clean_text, bool(actions))
    if not clean_text and actions:
        first = actions[0]
        if first["kind"] == "open":
            clean_text = f"Opening {first['target'].title()} for you, sir."
        elif first["kind"] == "close":
            clean_text = f"Closing {first['target'].title()} now, sir."
        elif first["kind"] == "folder":
            clean_text = f"Opening your {first['target'].replace('_', ' ')} folder, sir."
        elif first["kind"] == "send_file":
            clean_text = f"Searching for {first['target']} and sending it over now, sir."
        else:
            clean_text = "Right away, sir."
    return clean_text, actions


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = None
    use_search: bool = False
    lat: Optional[float] = None
    lon: Optional[float] = None
    pc_token: Optional[str] = None


class DirectPCRequest(BaseModel):
    kind: str
    target: str
    pc_token: Optional[str] = None


class TTSRequest(BaseModel):
    text: str


@app.get("/")
async def index():
    return FileResponse("index.html")


@app.get("/health")
@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/pc/next")
async def pc_next(x_pc_token: str = Header(default="")):
    if not token_matches(x_pc_token):
        raise HTTPException(status_code=401, detail="Invalid PC token")
    if _pc_queue:
        return {"action": _pc_queue.popleft()}
    return {"action": None}


@app.post("/api/pc/run")
async def pc_run(req: DirectPCRequest, x_pc_token: str = Header(default="")):
    provided = x_pc_token or (req.pc_token or "")
    if not token_matches(provided):
        raise HTTPException(status_code=401, detail="Invalid PC token")
    act = validate_single_action(req.kind, req.target)
    if not act:
        raise HTTPException(status_code=400, detail="Invalid PC action")
    _pc_queue.append(act)
    return {"status": "queued", "action": act}


@app.post("/api/pc/upload")
async def pc_upload(file: UploadFile = File(...), x_pc_token: str = Header(default="")):
    if not token_matches(x_pc_token):
        raise HTTPException(status_code=401, detail="Invalid PC token")
    data = await file.read()
    if len(data) > MAX_SHARED_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit")

    safe_name = os.path.basename(file.filename or "file").strip() or "file"
    fid = uuid.uuid4().hex
    path = os.path.join(SHARED_DIR, fid)
    with open(path, "wb") as f:
        f.write(data)

    if len(_shared_files) == _shared_files.maxlen:
        old = _shared_files[0]
        try:
            if os.path.exists(old["path"]):
                os.remove(old["path"])
        except Exception:
            pass

    entry = {
        "id": fid,
        "name": safe_name,
        "size": len(data),
        "ts": time.time(),
        "path": path,
    }
    _shared_files.append(entry)
    return {"status": "ok", "id": fid, "name": safe_name, "size": len(data)}


@app.get("/api/files/list")
async def files_list(x_pc_token: str = Header(default="")):
    if not token_matches(x_pc_token):
        raise HTTPException(status_code=401, detail="Invalid PC token")
    items = [
        {"id": f["id"], "name": f["name"], "size": f["size"], "ts": f["ts"]}
        for f in reversed(_shared_files)
    ]
    return {"files": items}


@app.get("/api/files/download/{file_id}")
async def files_download(
    file_id: str,
    x_pc_token: str = Header(default=""),
    token: str = Query(default=""),
):
    if not token_matches(x_pc_token or token):
        raise HTTPException(status_code=401, detail="Invalid PC token")
    for f in _shared_files:
        if f["id"] == file_id and os.path.exists(f["path"]):
            return FileResponse(f["path"], filename=f["name"])
    raise HTTPException(status_code=404, detail="File not found or expired")


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request, x_pc_token: str = Header(default="")):
    client = get_genai_client()
    user_msg = (req.message or "").strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")

    extra_context = [f"Current server time (UTC): {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    if req.lat is not None and req.lon is not None:
        w = await asyncio.to_thread(fetch_weather_summary, req.lat, req.lon)
        if w:
            extra_context.append(f"Background user context (DO NOT reveal unless asked): {w}")

    provided_token = x_pc_token or (req.pc_token or "")
    pc_authorized = token_matches(provided_token)
    if pc_authorized:
        extra_context.append("PC Bridge is CONNECTED and ready.")
    else:
        extra_context.append("PC Bridge is NOT connected for this request.")

    system_instruction = BASE_SYSTEM_PROMPT + "\n\n" + "\n".join(extra_context)

    contents: List[types.Content] = []
    for item in (req.history or [])[-16:]:
        role = item.get("role", "user")
        if role not in ("user", "model"):
            role = "user"
        text = item.get("text") or item.get("content") or ""
        if not text and isinstance(item.get("parts"), list) and item["parts"]:
            p0 = item["parts"][0]
            text = p0.get("text", "") if isinstance(p0, dict) else str(p0)
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=str(text))]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_msg)]))

    def _call_model(model_name: str, with_search: bool):
        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": 0.6,
        }
        if with_search:
            cfg_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        return client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )

    response = None
    for model_name in (PRIMARY_MODEL, FALLBACK_MODEL):
        try:
            response = await asyncio.to_thread(_call_model, model_name, req.use_search)
            break
        except Exception:
            if req.use_search:
                try:
                    response = await asyncio.to_thread(_call_model, model_name, False)
                    break
                except Exception:
                    continue
            continue

    if response is None or not getattr(response, "text", None):
        return JSONResponse({"reply": "My apologies, sir. I encountered a brief signal interruption."})

    reply_text, actions = extract_and_validate_actions(response.text)
    queued_actions = []
    if pc_authorized and actions:
        for act in actions:
            _pc_queue.append(act)
            queued_actions.append(act)

    return JSONResponse({"reply": reply_text, "pc_actions": queued_actions})


@app.post("/api/tts")
async def tts(req: TTSRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    text = text[:1200]

    async def _synthesize() -> bytes:
        communicate = edge_tts.Communicate(
            text=text,
            voice=MALE_VOICE,
            rate=VOICE_RATE,
            pitch=VOICE_PITCH,
        )
        chunks = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    try:
        audio_bytes = await asyncio.wait_for(_synthesize(), timeout=TTS_TIMEOUT)
    except Exception:
        raise HTTPException(status_code=504, detail="TTS timed out")

    return Response(content=audio_bytes, media_type="audio/mpeg")
