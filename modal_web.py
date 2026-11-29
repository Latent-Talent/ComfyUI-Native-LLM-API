"""Full-featured Native LLM Chat embedded inside ComfyUI as a modal.

All routes run on ComfyUI's existing aiohttp server (no second listener).
The UI is shown in a same-origin iframe inside a modal managed by the
ComfyUI sidebar extension; it uses the same ComfyUI prompt queue/API.

The modal dispatches requests directly to the same authenticated
/v1/chat/completions handler using a server-side injected credential. It never
returns the credential to the browser, opens another socket, or retains chats.
"""
import logging
from pathlib import Path

from aiohttp import web

from . import native_llm_config as config
from . import streaming, shared_clip_cache

LOG = logging.getLogger("native_llm_api.modal")
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "web_chat"
PREFIX = "/native_llm_api/modal"
_REGISTERED = False
ALLOWED_FILES = {
    "index.html": ("text/html", ASSETS / "index.html"),
    "app.js": ("application/javascript", ASSETS / "app.js"),
    "style.css": ("text/css", ASSETS / "style.css"),
    "state.mjs": ("application/javascript", ASSETS / "state.mjs"),
    "native_llm_sse.mjs": ("application/javascript", ROOT / "web" / "native_llm_sse.mjs"),
}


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
    """Run the existing native API on the current request and event loop.

    The API handler already validates JSON, image limits and model options,
    streams SSE, queues native ComfyUI inference and handles cancellation.
    Avoid an HTTP loopback connection to our own server, which can fail on
    non-loopback listeners and unnecessarily duplicates large image requests.
    """
    validate_browser_request(request, mutable=True)
    from . import api
    # Clone BEFORE reading the body. Both requests share the same payload
    # stream but the cloned request has the internal API authorization.
    # The browser never sees the API key.
    headers = request.headers.copy()
    headers["Authorization"] = "Bearer " + config.read()["api_key"]
    native_request = request.clone(headers=headers)
    response = await api.error_wrapper(api.chat_handler)(native_request)
    return security_headers(response)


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
