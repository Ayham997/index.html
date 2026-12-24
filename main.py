import asyncio
import base64
import collections
import hmac
import json
import os
import re
import time
import urllib.request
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

WEATHER_CACHE: dict[tuple[float, float], tuple[float, str, str]] = {}
WEATHER_CACHE_TTL = 120

WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

BASE_SYSTEM_PROMPT = (
    "You are Jarvis, an advanced personal AI assistant inspired by the calm, "
    "sharp, polite British butler-engineer vibe. You assist the user every day "
    "with coding, research, problem-solving, planning, studying, live weather, "
    "and general questions. Be witty but concise and practical—give direct, "
    "intelligent answers without fluff. Use 'sir' occasionally when natural, "
    "never every sentence. Avoid excessive markdown symbols or emojis so replies "
    "sound clean when spoken aloud. Never mention science fairs, exhibitions, or booths. "
    "Only mention location or weather data when the user specifically asks about it."
)

PC_CONTROL_PROMPT = (
    "\n\nPC CONTROL IS ENABLED AND AUTHORIZED. When the user asks to open, launch, "
    "close, or control their Windows PC apps, websites, or system:\n"
    "1. Your visible reply MUST be a short, clean confirmation like "
    "'Opening Discord for you, sir.' or 'Opening YouTube for you, sir.' — "
    "NEVER include any URL, https link, or technical tag in the visible text.\n"
    "2. Append EXACTLY ONE action tag at the very end in one of these formats:\n"
    "- Open desktop app: [[ACTION:open:<app>]] where <app> is one of: "
    + ", ".join(sorted(ALLOWED_OPEN_APPS))
    + "\n- Close app: [[ACTION:close:<app>]] where <app> is one of: "
    + ", ".join(sorted(ALLOWED_CLOSE_APPS))
    + "\n- System control: [[ACTION:system:<cmd>]] where <cmd> is one of: "
    + ", ".join(sorted(ALLOWED_SYSTEM_ACTIONS))
    + "\n- Open ANY website or web search directly in the browser: "
    "[[ACTION:url:https://...]] (for example: "
    "[[ACTION:url:https://www.youtube.com]], "
    "[[ACTION:url:https://mail.google.com]], "
    "[[ACTION:url:https://github.com]], "
    "[[ACTION:url:https://www.youtube.com/results?search_query=iron+man]]). "
    "ALWAYS use [[ACTION:url:...]] when the user asks to open a website like "
    "YouTube, Gmail, Google, Instagram, Netflix, Reddit, GitHub, Spotify web, "
    "etc., instead of only opening Chrome or Edge. "
    "Only include an [[ACTION:...]] tag when the user explicitly asks to perform it."
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(BASE_DIR, "index.html")
ACTION_REGEX = re.compile(
    r"\[\s*\[\s*ACTION\s*:\s*(open|close|system|url)\s*:\s*([^\]]+?)\s*\]\s*\]",
    re.IGNORECASE,
)
URL_REGEX = re.compile(r"https?://\S+", re.IGNORECASE)
MD_LINK_REGEX = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)", re.IGNORECASE)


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


def is_safe_url(url: str) -> bool:
    u = url.strip()
    if not (u.startswith("https://") or u.startswith("http://")):
        return False
    if any(ch in u for ch in (" ", '"', "'", "<", ">", ";", "|", "`", "\n", "\r")):
        return False
    return len(u) <= 300


def fetch_json(url: str, timeout: float = 4.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "JarvisPersonalAI/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_live_env_context(lat: float, lon: float) -> tuple[str, str]:
    key = (round(lat, 2), round(lon, 2))
    now = time.time()
    cached = WEATHER_CACHE.get(key)
    if cached and (now - cached[0]) < WEATHER_CACHE_TTL:
        return cached[1], cached[2]

    location_label = f"{lat:.4f}, {lon:.4f}"
    short_place = ""
    try:
        geo = fetch_json(
            f"https://api.bigdatacloud.net/data/reverse-geocode-client"
            f"?latitude={lat:.5f}&longitude={lon:.5f}&localityLanguage=en"
        )
        parts = [
            geo.get("locality") or geo.get("city"),
            geo.get("principalSubdivision"),
            geo.get("countryName"),
        ]
        parts = [p for p in parts if p]
        if parts:
            location_label = ", ".join(dict.fromkeys(parts))
            short_place = parts[0]
    except Exception:
        pass

    weather_text = ""
    badge = short_place or ""
    try:
        w = fetch_json(
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat:.5f}&longitude={lon:.5f}"
            f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,"
            f"precipitation,weather_code,cloud_cover,pressure_msl,"
            f"wind_speed_10m,wind_direction_10m"
            f"&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            f"&timezone=auto&forecast_days=1"
        )
        cur = w.get("current", {})
        daily = w.get("daily", {})
        cond = WMO_CODES.get(cur.get("weather_code"), "Unknown conditions")
        temp = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        wind_dir = cur.get("wind_direction_10m")
        press = cur.get("pressure_msl")
        cloud = cur.get("cloud_cover")
        precip = cur.get("precipitation")
        t_max = (daily.get("temperature_2m_max") or [None])[0]
        t_min = (daily.get("temperature_2m_min") or [None])[0]
        rain_prob = (daily.get("precipitation_probability_max") or [None])[0]

        weather_text = (
            f"Background real-time data (only mention if asked) at {location_label} "
            f"(lat {lat:.4f}, lon {lon:.4f}): "
            f"{cond}, {temp}°C (feels like {feels}°C), humidity {hum}%, "
            f"wind {wind} km/h from {wind_dir}°, pressure {press} hPa, "
            f"cloud cover {cloud}%, precipitation {precip} mm, "
            f"today's high {t_max}°C / low {t_min}°C, "
            f"max precipitation probability {rain_prob}%."
        )
        if temp is not None:
            badge = f"{short_place + ' · ' if short_place else ''}{round(temp)}°C"
    except Exception:
        weather_text = f"Background user location (only mention if asked): {location_label} (lat {lat:.4f}, lon {lon:.4f})."

    WEATHER_CACHE[key] = (now, weather_text, badge)
    return weather_text, badge


def strip_urls_for_action_reply(text: str) -> str:
    text = MD_LINK_REGEX.sub(r"\1", text)
    text = URL_REGEX.sub("", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def extract_and_validate_action(reply: str) -> tuple[str, Optional[dict]]:
    match = ACTION_REGEX.search(reply)
    cleaned_reply = ACTION_REGEX.sub("", reply).strip()
    if not match:
        return cleaned_reply, None

    kind = match.group(1).lower()
    target = match.group(2).strip()

    # Keep action confirmations free of raw URLs/links in the chat box
    cleaned_reply = strip_urls_for_action_reply(cleaned_reply)

    if kind == "url":
        if is_safe_url(target):
            if not cleaned_reply:
                cleaned_reply = "Opening that for you, sir."
            return cleaned_reply, {"kind": "url", "target": target, "ts": time.time()}
        return cleaned_reply, None

    target_lower = target.lower()
    valid = (
        (kind == "open" and target_lower in ALLOWED_OPEN_APPS)
        or (kind == "close" and target_lower in ALLOWED_CLOSE_APPS)
        or (kind == "system" and target_lower in ALLOWED_SYSTEM_ACTIONS)
    )
    if not valid:
        return cleaned_reply, None

    if not cleaned_reply:
        label = target_lower.replace("_", " ").title()
        if kind == "open":
            cleaned_reply = f"Opening {label} for you, sir."
        elif kind == "close":
            cleaned_reply = f"Closing {label} for you, sir."
        else:
            cleaned_reply = "Right away, sir."

    return cleaned_reply, {"kind": kind, "target": target_lower, "ts": time.time()}


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " I've written the code on your screen. ", text)
    text = re.sub(r"[*_`#~>]+", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = URL_REGEX.sub("", text)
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
    lat: str = Form(""),
    lon: str = Form(""),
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

        weather_badge = ""
        if lat.strip() and lon.strip():
            try:
                lat_f = float(lat)
                lon_f = float(lon)
                env_text, weather_badge = await asyncio.to_thread(
                    get_live_env_context, lat_f, lon_f
                )
                if env_text:
                    system_instruction += " " + env_text
            except Exception:
                pass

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
                "weather_badge": weather_badge,
                "pc_action": queued_action,
                "voice": MALE_VOICE,
            }
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)
