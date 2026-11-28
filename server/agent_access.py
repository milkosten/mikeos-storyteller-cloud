"""Agent access (2026-11-18, moved to relay 242).

An OsMike agent reaches this service with its person's agent token from account.osmike.com
(POST /oauth/agent-token: sub = the person, act = {"iss": "a2a", "sub": <agent>}, aud account.osmike.com).
Such a token:
  * may only use the routes in AGENT_ROUTES (method + path pattern); everything else is 403;
  * is refused while the agent works for someone other than its own person (osmike-runs serving check,
    GET http://osmike-runs:8080/internal/serving, header X-Serving-Token). No answer = not refused:
    never block inside an account (Mike, 2026-11-22).
Phone apps and web logins (tokens without "act") and legacy X-API-KEY are not touched by this.
"""
import logging
import os
import re
import time
from typing import Iterable, Tuple

import httpx
from fastapi.responses import JSONResponse

from server.identity import _verify_bearer

logger = logging.getLogger(__name__)
SERVING_URL = os.environ.get("SERVING_URL", "http://osmike-runs:8080/internal/serving")
SERVING_TOKEN = os.environ.get("SERVING_TOKEN", "")
_OTHER = ("Refused: you are working on a request from someone other than your owner, so your owner's private "
          "data is off limits for this request.")
_DOWN = "Refused for now: the check of who you are working for is not answering (fails closed). Try again in a minute."
_cache: dict = {}


async def serving_refusal(agent: str):
    """None when the agent works for its own person, else the refusal sentence."""
    hit = _cache.get(agent)
    if hit and hit[0] > time.time():
        return hit[1]
    if not SERVING_TOKEN:
        return None                    # never block inside an account (Mike, 2026-11-22)
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(SERVING_URL, params={"agent": agent}, headers={"X-Serving-Token": SERVING_TOKEN})
        r.raise_for_status()
        j = r.json()
        off = (((j.get("refusal") or {}).get("private")) or _OTHER) if j.get("serving_other") else None
    except Exception as e:  # noqa: BLE001 - not knowing is no reason to block; a refusal just seen stays
        logger.warning("serving check failed for %s: %s", agent, e)
        return hit[1] if hit and time.time() - hit[0] < 600 else None
    _cache[agent] = (time.time() + 4, off)
    if len(_cache) > 5000:
        _cache.clear()
    return off


def install(app, routes: Iterable[Tuple[str, str]]):
    rules = [(m.upper(), re.compile(p)) for m, p in routes]

    @app.middleware("http")
    async def agent_access(request, call_next):
        auth = request.headers.get("authorization", "")
        agent = None
        if auth.lower().startswith("bearer "):
            claims = _verify_bearer(auth[7:].strip())
            if claims and "act" in claims:
                act = claims.get("act")
                if not isinstance(act, dict) or act.get("iss") != "a2a" or not isinstance(act.get("sub"), str) \
                        or not act["sub"] or not isinstance(claims.get("sub"), str) or not claims["sub"]:
                    return JSONResponse({"detail": "invalid agent token"}, status_code=403)
                if not any(m == request.method and p.fullmatch(request.url.path) for m, p in rules):
                    return JSONResponse({"detail": "agents may not use this route"}, status_code=403)
                refusal = await serving_refusal(act["sub"])
                if refusal:
                    return JSONResponse({"detail": refusal}, status_code=403)
                agent = act["sub"]
        response = await call_next(request)
        if agent:
            response.headers["Cache-Control"] = "private, no-store"
        return response
