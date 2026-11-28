"""Server-side TTS client for mikeos-storyteller-cloud.

Turns a chapter's / segment's text into a spoken MP3. Two ways, chosen by env (tokens stay SERVER-SIDE ONLY,
the apps never hold them; they get audio through this cloud's own authenticated proxy endpoints):

1. Engine mode (2026-11-28, the live path on relay 242): OmniVoice over its OpenAI-style `/v1/audio/speech`.
   TTS_ENGINE_URL  = the fast osmike-tts on Kittelfjäll (from 242: http://172.18.0.1:21610)
   TTS_ENGINE_FALLBACK_URL = the 242 CPU engine (http://mikevoice:3900), used when the first one fails
   TTS_ENGINE_KEY  = the engine key (same OMNIVOICE_API_KEY mikevoice-web uses)
   TTS_VOICE       = the narrator voice (OmniVoice `instruct`), default "male, middle-aged, low pitch"
   TTS_CACHE_DIR   = where finished MP3s are kept (RAID6 volume), so a part is synthesized once, ever.
   TTS_EN_URL + TTS_EN_VOICE = English goes to KittenTTS first (fast English voice on the 242 engine), then OmniVoice.
   The engine can take ~10 s per sentence on CPU, so the proxy offers `?wait=0` (202 while it is being made).
2. Legacy mode: tts.osmike.com `/api/tts` (TTS_URL + TTS_TOKEN), which caches on its own box.

Never-trust-200: `synthesize` verifies the result is a real MP3 (> MIN_MP3_BYTES), else it raises TTSError.
The proxy translates a TTSError into a clean 502/503, never a fake 200 with an empty body.
"""
import asyncio
import hashlib
import logging
import os
import re
from typing import Dict, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

# Legacy service (tts.osmike.com). Token is server-side only (never client-facing / never git).
TTS_URL = os.environ.get("TTS_URL", "https://tts.osmike.com").rstrip("/")
TTS_TOKEN = os.environ.get("TTS_TOKEN", "")

# Engine mode (OmniVoice /v1/audio/speech).
ENGINE_URL = os.environ.get("TTS_ENGINE_URL", "").rstrip("/")
ENGINE_FALLBACK_URL = os.environ.get("TTS_ENGINE_FALLBACK_URL", "").rstrip("/")
ENGINE_KEY = os.environ.get("TTS_ENGINE_KEY", "").strip()
VOICE = os.environ.get("TTS_VOICE", "male, middle-aged, low pitch").strip()
CACHE_DIR = os.environ.get("TTS_CACHE_DIR", "").rstrip("/")
# English first on KittenTTS (the 242 engine; ~real time on CPU, OmniVoice on CPU is ~6x slower than real time).
EN_URL = os.environ.get("TTS_EN_URL", "").rstrip("/")
EN_VOICE = os.environ.get("TTS_EN_VOICE", "expr-voice-2-m").strip()
ENGINE_CHUNK = 1400          # osmike-tts takes at most 3000 characters per call; parts are split on sentences
ENGINE_TIMEOUT = 600.0

# Supported narration languages (mikeos-tts: en|fr|sv; defaults en).
VALID_LANGS = ("en", "fr", "sv")

# tts.osmike.com hard cap per request (it sentence-splits + concatenates
# internally, so a full chapter fits in ONE request).
MAX_TTS_CHARS = 20000

# Never-trust-200: a valid MP3 for a real chapter is comfortably over this.
MIN_MP3_BYTES = 1024

# Approx MP3 bitrate -> duration estimate from size (mikeos-tts 96 kbps CBR, the OmniVoice engines 64 kbps).
_MP3_BITS_PER_SEC = (128000 if os.environ.get("TTS_EN_URL") else 64000) if ENGINE_URL else 96000

_engine_lock: Optional[asyncio.Lock] = None
_inflight: Dict[str, "asyncio.Task"] = {}


class TTSError(RuntimeError):
    """Raised when TTS synthesis fails or returns a non-audio / empty body."""


def engine_mode() -> bool:
    return bool(ENGINE_URL and ENGINE_KEY)


def is_configured() -> bool:
    """True when a TTS service is configured server-side (so audio is available)."""
    return engine_mode() or bool(TTS_TOKEN)


def normalize_lang(lang: Optional[str]) -> str:
    lang = (lang or "en").strip().lower()
    return lang if lang in VALID_LANGS else "en"


def estimate_duration_sec(byte_len: int) -> int:
    """Rough spoken duration from MP3 size (96 kbps CBR)."""
    if byte_len <= 0:
        return 0
    return int(round(byte_len * 8 / _MP3_BITS_PER_SEC))


async def _legacy_synthesize(
    text: str,
    lang: str = "en",
    *,
    voice: Optional[str] = None,
    timeout: float = 120.0,
) -> Tuple[bytes, bool]:
    """POST `text` to tts.osmike.com/api/tts -> (mp3_bytes, cache_hit).

    Server-side TTS_TOKEN auth. Verifies content-type is audio/mpeg and the body
    is a real MP3 (never-trust-200). Raises TTSError on any failure.
    """
    if not TTS_TOKEN:
        raise TTSError("TTS_TOKEN is not configured on the server")
    body = (text or "").strip()
    if not body:
        raise TTSError("empty text")
    if len(body) > MAX_TTS_CHARS:
        # tts caps at 20k; trim on a whitespace boundary so we still say most of it.
        body = body[:MAX_TTS_CHARS].rsplit(" ", 1)[0]

    payload = {"text": body, "lang": normalize_lang(lang)}
    if voice:
        payload["voice"] = voice

    try:
        async with httpx.AsyncClient(timeout=timeout) as c:
            r = await c.post(
                f"{TTS_URL}/api/tts",
                json=payload,
                headers={
                    "Authorization": f"Bearer {TTS_TOKEN}",
                    "Content-Type": "application/json",
                },
            )
    except httpx.HTTPError as e:
        raise TTSError(f"tts request failed: {e}") from e

    if r.status_code != 200:
        raise TTSError(f"tts returned HTTP {r.status_code}: {r.text[:200]}")

    ctype = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype != "audio/mpeg":
        raise TTSError(f"tts returned non-audio content-type {ctype!r}")

    data = r.content
    if not data or len(data) < MIN_MP3_BYTES:
        raise TTSError(f"tts returned too-small body ({len(data) if data else 0} bytes)")

    cache_hit = (r.headers.get("x-tts-cache") or "").strip().lower() == "hit"
    return data, cache_hit


# ---- engine mode -----------------------------------------------------------------------------------------------------
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _voice_spec(lang: str) -> str:
    return ("kitten:" + EN_VOICE) if (EN_URL and normalize_lang(lang) == "en") else ("omni:" + VOICE)


def cache_key(text: str, lang: str) -> str:
    return hashlib.sha256(("v2|%s|%s|%s" % (normalize_lang(lang), _voice_spec(lang), _clean(text))).encode()).hexdigest()


def _cache_path(key: str) -> Optional[str]:
    return os.path.join(CACHE_DIR, key[:2], key + ".mp3") if CACHE_DIR else None


def cached(text: str, lang: str = "en") -> Optional[bytes]:
    """The finished MP3 for this text when it was made before (engine mode), else None."""
    path = _cache_path(cache_key(text, lang))
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            data = f.read()
        return data if len(data) >= MIN_MP3_BYTES else None
    except OSError:
        return None


def _store(key: str, data: bytes) -> None:
    path = _cache_path(key)
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = "%s.%d.tmp" % (path, os.getpid())
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError as e:
        logger.warning("tts cache write failed: %s", e)


def chunks(text: str, limit: int = ENGINE_CHUNK):
    """Split on sentence ends into pieces of at most `limit` characters (a long sentence is cut on a space)."""
    text = _clean(text)
    if len(text) <= limit:
        return [text] if text else []
    out, cur = [], ""
    for sent in re.split(r"(?<=[.!?…])\s+", text):
        while len(sent) > limit:
            cut = sent[:limit].rsplit(" ", 1)[0] or sent[:limit]
            if cur:
                out.append(cur)
                cur = ""
            out.append(cut)
            sent = sent[len(cut):].strip()
        if cur and len(cur) + 1 + len(sent) > limit:
            out.append(cur)
            cur = sent
        else:
            cur = (cur + " " + sent).strip()
    if cur:
        out.append(cur)
    return out


def strip_id3(data: bytes) -> bytes:
    """Drop a leading ID3v2 tag so MP3 pieces can be joined into one stream."""
    if len(data) > 10 and data[:3] == b"ID3":
        size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        footer = 10 if data[5] & 0x10 else 0
        return data[10 + size + footer:]
    return data


async def _engine_call(client: httpx.AsyncClient, url: str, piece: str, lang: str, kitten: bool = False) -> bytes:
    payload = {"model": "kittentts", "input": piece, "voice": EN_VOICE, "response_format": "mp3"} if kitten else {
        "model": "omnivoice", "input": piece, "language": normalize_lang(lang), "instruct": VOICE, "response_format": "mp3"}
    r = await client.post(url + "/v1/audio/speech", json=payload, headers={"Authorization": "Bearer " + ENGINE_KEY})
    if r.status_code != 200:
        raise TTSError("engine HTTP %d" % r.status_code)
    if not r.content or len(r.content) < MIN_MP3_BYTES:
        raise TTSError("engine returned too-small body (%d bytes)" % len(r.content or b""))
    return r.content


async def _engine_make(text: str, lang: str) -> bytes:
    global _engine_lock
    if _engine_lock is None:
        _engine_lock = asyncio.Lock()
    parts = []
    async with _engine_lock:                     # one synthesis at a time (the engines take one each)
        async with httpx.AsyncClient(timeout=ENGINE_TIMEOUT) as c:
            for i, piece in enumerate(chunks(text)):
                data = None
                ways = [(u, False) for u in (ENGINE_URL, ENGINE_FALLBACK_URL) if u]
                if EN_URL and normalize_lang(lang) == "en":
                    ways.insert(0, (EN_URL, True))
                for url, kitten in ways:
                    try:
                        data = await _engine_call(c, url, piece, lang, kitten)
                        break
                    except (httpx.HTTPError, TTSError) as e:
                        logger.warning("tts engine %s failed: %s", "kitten" if kitten else url, e)
                if data is None:
                    raise TTSError("no voice engine answered")
                parts.append(data if i == 0 else strip_id3(data))
    return b"".join(parts)


def _task(body: str, lang: str) -> "asyncio.Task":
    """The one synthesis task for this text (started now, or the one already running)."""
    key = cache_key(body, lang)
    task = _inflight.get(key)
    if task is None or task.done():
        task = asyncio.ensure_future(_engine_make(body, lang))
        _inflight[key] = task

        def _done(t, key=key):
            if not t.cancelled() and t.exception() is None:
                _store(key, t.result())
            elif not t.cancelled():
                logger.warning("tts synthesis failed: %s", t.exception())
            _inflight.pop(key, None)
        task.add_done_callback(_done)
    return task


async def _engine_synthesize(text: str, lang: str) -> Tuple[bytes, bool]:
    body = _clean(text)
    if not body:
        raise TTSError("empty text")
    hit = cached(body, lang)
    if hit:
        return hit, True
    data = await asyncio.shield(_task(body, lang))
    return data, False


def preparing(text: str, lang: str = "en") -> bool:
    """True while this text is being synthesized right now."""
    t = _inflight.get(cache_key(text, lang))
    return bool(t and not t.done())


def start(text: str, lang: str = "en") -> None:
    """Start making the audio in the background (engine mode); a no-op when it exists or is being made.
    Must be called from the event loop (the request handlers)."""
    body = _clean(text)
    if not engine_mode() or not body or cached(body, lang):
        return
    _task(body, lang)


async def synthesize(text: str, lang: str = "en", *, voice: Optional[str] = None,
                     timeout: float = 120.0) -> Tuple[bytes, bool]:
    """text -> (mp3_bytes, cache_hit). Engine mode when configured, else tts.osmike.com. Raises TTSError."""
    if engine_mode():
        return await _engine_synthesize(text, lang)
    return await _legacy_synthesize(text, lang, voice=voice, timeout=timeout)
