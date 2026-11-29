"""Full-featured Native LLM Chat embedded inside ComfyUI as a modal.

All routes run on ComfyUI's existing aiohttp server (no second listener).
The UI is shown in a same-origin iframe inside a modal managed by the
ComfyUI sidebar extension; it uses the same ComfyUI prompt queue/API.

The internal chat proxy never returns the configured API credential to the
browser, never takes a user-supplied upstream URL, and does not retain chats.
"""
import asyncio
import json
import logging
from pathlib import Path

import aiohttp
from aiohttp import web

from . import native_llm_config as config
from . import streaming, shared_clip_cache

LOG = logging.getLogger("native_llm_api.modal")
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "web_chat"
PREFIX = "/native_llm_api/modal"
MAX_BODY_BYTES = 48 * 1024 * 1024
_REGISTERED = False
ALLOWED_FILES = {
    "index.html": ("text/html", ASSETS / "index.html"),
    "app.js": ("application/javascript", ASSETS / "app.js"),
    "style.css": ("text/css", ASSETS / "style.css"),
    "state.mjs": ("application/javascript", ASSETS / "state.mjs"),
    "native_llm_sse.mjs": ("application/javascript", ROOT / "web" / "native_llm_sse.mjs"),
}


def backend_url():
    """Fixed loopback target: ComfyUI's existing HTTP port, not a remote proxy."""
    from comfy.cli_args import args
    port = int(args.port)
    if not (1 <= port <= 65535):
        raise RuntimeError("Invalid ComfyUI HTTP port")
    return f"http://127.0.0.1:{port}"


def security_headers(response):
    # This HTML is embedded ONLY by the same-origin ComfyUI frontend.
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data: blob:; "
        "font-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'"
    )
    return response


def validate_browser_request(request, *, mutable=False):
    origin = request.headers.get("Origin")
    if origin and origin.rstrip("/") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(text="Cross-origin requests are disabled")
    if request.headers.get("Sec-Fetch-Site", "") not in ("", "none", "same-origin"):
        raise web.HTTPForbidden(text="Cross-site requests are disabled")
    if mutable and request.headers.get("X-Native-LLM-Modal") != "1":
        # This non-simple request header prevents cross-site HTML forms from
        # exercising the authenticated internal API proxy.
        raise web.HTTPForbidden(text="Native LLM modal request header required")


async def asset(request):
    validate_browser_request(request)
    if request.path == PREFIX:
        raise web.HTTPFound(PREFIX + "/")
    name = request.path.rsplit("/", 1)[-1] or "index.html"
    if name == "modal":
        name = "index.html"
    if name not in ALLOWED_FILES:
        raise web.HTTPNotFound()
    mime, filename = ALLOWED_FILES[name]
    response = web.FileResponse(
        filename, headers={"Content-Type": mime + "; charset=utf-8"}
    )
    return security_headers(response)


async def ping(request):
    validate_browser_request(request)
    return security_headers(web.json_response({
        "auth_required": False,
        "transport": "comfyui-modal",
    }))


async def bootstrap(request):
    validate_browser_request(request)
    from . import api
    settings = config.read()
    return security_headers(web.json_response({
        "models": api.models(),
        "settings": {key: settings.get(key) for key in (
            "model", "max_tokens", "temperature", "top_p", "top_k",
            "min_p", "repetition_penalty", "thinking", "mtp", "sampling",
        )},
        "mtp_options": sorted(config.MTP),
    }))


async def status(request):
    validate_browser_request(request)
    from server import PromptServer
    running, waiting = PromptServer.instance.prompt_queue.get_current_queue_volatile()
    return security_headers(web.json_response({
        "online": True, "running": len(running), "queued": len(waiting),
        "shared_clip": shared_clip_cache.stats(),
        "vision": streaming.latest_vision_status(),
    }))


async def chat(request):
    """Forward only chat completions, with the existing API key server-side."""
    validate_browser_request(request, mutable=True)
    if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
        raise web.HTTPRequestEntityTooLarge(
            max_size=MAX_BODY_BYTES, actual_size=request.content_length
        )
    try:
        # aiohttp request.read() accumulates the full request, respecting
        # ComfyUI's client_max_size as well as our explicit cap.
        raw = await request.read()
        if len(raw) > MAX_BODY_BYTES:
            raise web.HTTPRequestEntityTooLarge(
                max_size=MAX_BODY_BYTES, actual_size=len(raw)
            )
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return security_headers(web.json_response(
            {"error": "Invalid JSON request"}, status=400
        ))
    if (not isinstance(payload, dict)
            or not isinstance(payload.get("messages"), list)
            or not isinstance(payload.get("model"), str)):
        return security_headers(web.json_response(
            {"error": "model and messages are required"}, status=400
        ))

    # The full modal always streams; native /v1 validates the other options.
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    headers = {
        "Authorization": "Bearer " + config.read()["api_key"],
        "Content-Type": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=None, connect=12, sock_connect=12)
    try:
        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
            async with client.post(
                backend_url() + "/v1/chat/completions",
                data=json.dumps(payload), headers=headers
            ) as upstream:
                if upstream.status != 200:
                    message = (await upstream.content.read(16384)).decode(
                        "utf-8", "replace"
                    )
                    # Return standard OpenAI error structure untouched.
                    return security_headers(web.Response(
                        status=upstream.status, text=message,
                        content_type="application/json"
                    ))
                response = security_headers(web.StreamResponse(
                    status=200, headers={
                        "Content-Type": "text/event-stream; charset=utf-8",
                        "X-Accel-Buffering": "no",
                    }
                ))
                await response.prepare(request)
                try:
                    async for chunk in upstream.content.iter_chunked(16384):
                        await response.write(chunk)
                    await response.write_eof()
                except (ConnectionResetError, asyncio.CancelledError):
                    # Closing the upstream connection signals cancellation to
                    # the existing ComfyUI native generation task.
                    pass
                return response
    except (aiohttp.ClientError, TimeoutError, ConnectionError):
        return security_headers(web.json_response(
            {"error": "Native ComfyUI API unavailable"}, status=503
        ))


def add_routes(routes):
    """Register on ComfyUI's existing server, before the router is frozen."""
    routes.get(PREFIX)(asset)
    routes.get(PREFIX + "/")(asset)
    for filename in ALLOWED_FILES:
        routes.get(PREFIX + "/" + filename)(asset)
    routes.get(PREFIX + "/api/ping")(ping)
    routes.get(PREFIX + "/api/bootstrap")(bootstrap)
    routes.get(PREFIX + "/api/status")(status)
    routes.post(PREFIX + "/api/chat")(chat)


def register_routes():
    global _REGISTERED
    if _REGISTERED:
        return
    from server import PromptServer
    add_routes(PromptServer.instance.routes)
    _REGISTERED = True
    LOG.info("Full Native LLM chat registered as a ComfyUI modal (no additional port)")
