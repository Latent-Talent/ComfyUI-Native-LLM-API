"""Standalone native LLM web chat (separate port, same ComfyUI backend).

UI: http://127.0.0.1:8189 by default, served by an aiohttp AppRunner on
ComfyUI's event loop. Model inference is still the existing /v1 API and normal
ComfyUI queue. No second inference process, CORS exception, browser API-key
exposure, or server-side chat history.

For LAN: NATIVE_LLM_WEB_HOST=0.0.0.0 requires the existing Native LLM API
key in the browser's connection dialog. It is kept in JS memory only.
"""
import asyncio
import hmac
import json
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from . import native_llm_config as config
from . import streaming, shared_clip_cache

LOG = logging.getLogger("native_llm_api.web_chat")
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "web_chat"
_MAX_BODY = 48 * 1024 * 1024
_WEB_SCHEDULED = False
_WEB_RUNNER = None


def web_port():
    try:
        port = int(os.environ.get("NATIVE_LLM_WEB_PORT", "8189"))
        if 1024 <= port <= 65535:
            return port
    except (TypeError, ValueError):
        pass
    raise ValueError("NATIVE_LLM_WEB_PORT must be in the range 1024-65535")


def web_host():
    return os.environ.get("NATIVE_LLM_WEB_HOST", "127.0.0.1").strip()


def requires_auth():
    return web_host() not in ("127.0.0.1", "::1", "localhost")


def backend_url():
    """Local ComfyUI listener: no public URL or client-controlled proxy target."""
    override = os.environ.get("NATIVE_LLM_WEB_BACKEND_PORT", "")
    if override:
        port = int(override)
    else:
        from comfy.cli_args import args
        port = int(args.port)
    if not (1 <= port <= 65535):
        raise ValueError("Invalid ComfyUI backend port")
    return f"http://127.0.0.1:{port}"


@web.middleware
async def web_security(request, handler):
    # Do not let cross-site pages trigger inference or leak chat via DNS
    # rebinding, even when the standalone server listens on localhost.
    origin = request.headers.get("Origin")
    if origin and origin.rstrip("/") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(text="Cross-origin access is disabled")
    if request.headers.get("Sec-Fetch-Site", "") not in (
        "", "same-origin", "none",
    ):
        raise web.HTTPForbidden(text="Cross-site requests are disabled")
    if not requires_auth():
        host = request.host.split(":", 1)[0].strip("[]").lower()
        if host not in ("localhost", "127.0.0.1", "::1"):
            raise web.HTTPForbidden(text="Unrecognized local host")
    if request.path.startswith("/api/") and request.path != "/api/ping":
        if requires_auth():
            supplied = request.headers.get("X-Native-LLM-Key", "")
            expected = config.read().get("api_key", "")
            if not supplied or not hmac.compare_digest(supplied, expected):
                raise web.HTTPUnauthorized(text=json.dumps({
                    "error": "Enter the Native LLM API key in the Connection dialog"
                }), content_type="application/json")
    response = await handler(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src 'self' data: blob:; "
        "font-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    )
    return response


async def static_file(request):
    name = request.match_info.get("name", "index.html")
    if name not in ("index.html", "app.js", "style.css", "state.mjs", "native_llm_sse.mjs"):
        raise web.HTTPNotFound()
    path = (ROOT / "web" / name) if name == "native_llm_sse.mjs" else (ASSETS / name)
    content_type = {
        "index.html": "text/html",
        "app.js": "application/javascript",
        "style.css": "text/css",
        "state.mjs": "application/javascript",
        "native_llm_sse.mjs": "application/javascript",
    }[name]
    return web.FileResponse(path, headers={"Content-Type": content_type + "; charset=utf-8"})


async def ping(request):
    return web.json_response({"auth_required": requires_auth(), "port": web_port()})


async def bootstrap(request):
    from . import api as native_api
    settings = config.read()
    public_settings = {name: settings.get(name) for name in (
        "model", "max_tokens", "temperature", "top_p", "top_k", "min_p",
        "repetition_penalty", "thinking", "mtp", "sampling",
    )}
    return web.json_response({
        "models": native_api.models(),
        "settings": public_settings,
        "mtp_options": sorted(config.MTP),
    })


async def status(request):
    from server import PromptServer
    queue = PromptServer.instance.prompt_queue
    running, waiting = queue.get_current_queue_volatile()
    return web.json_response({
        "online": True,
        "running": len(running),
        "queued": len(waiting),
        "shared_clip": shared_clip_cache.stats(),
        "vision": streaming.latest_vision_status(),
    })


async def chat_proxy(request):
    """Forward chat JSON to local authenticated /v1/chat/completions.

    It is never a general proxy. No client-specified URL or authentication is
    forwarded, and private API credentials are never returned to the browser.
    """
    if request.content_length is not None and request.content_length > _MAX_BODY:
        raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BODY, actual_size=request.content_length)
    try:
        payload = await request.read()
        if len(payload) > _MAX_BODY:
            raise web.HTTPRequestEntityTooLarge(max_size=_MAX_BODY, actual_size=len(payload))
        body = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return web.json_response({"error": "Invalid JSON request"}, status=400)
    if (not isinstance(body, dict) or not isinstance(body.get("messages"), list)
            or not isinstance(body.get("model"), str)):
        return web.json_response({"error": "model and messages are required"}, status=400)
    # Web chat always streams; leave model validation to the native API.
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    timeout = aiohttp.ClientTimeout(total=None, connect=12, sock_connect=12)
    headers = {
        "Authorization": "Bearer " + config.read()["api_key"],
        "Content-Type": "application/json",
    }
    try:
        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
            async with client.post(
                backend_url() + "/v1/chat/completions", data=json.dumps(body),
                headers=headers,
            ) as upstream:
                if upstream.status != 200:
                    error = (await upstream.content.read(16384)).decode("utf-8", "replace")
                    return web.Response(status=upstream.status, text=error,
                                        content_type="application/json")
                response = web.StreamResponse(
                    status=200, headers={
                        "Content-Type": "text/event-stream; charset=utf-8",
                        "Cache-Control": "no-store",
                        "X-Accel-Buffering": "no",
                    },
                )
                await response.prepare(request)
                try:
                    async for chunk in upstream.content.iter_chunked(16384):
                        await response.write(chunk)
                    await response.write_eof()
                except (ConnectionResetError, asyncio.CancelledError):
                    # Closing the backend ClientSession also propagates
                    # cancellation to ComfyUI's generation request.
                    pass
                return response
    except (aiohttp.ClientError, TimeoutError, ConnectionError):
        return web.json_response(
            {"error": "Native ComfyUI API is unavailable; check that ComfyUI is running"},
            status=503,
        )


def create_app():
    app = web.Application(middlewares=[web_security], client_max_size=_MAX_BODY)
    app.router.add_get("/", static_file, name="index")
    for name in ("app.js", "style.css", "state.mjs", "native_llm_sse.mjs"):
        app.router.add_get("/" + name, static_file)
    app.router.add_get("/api/ping", ping)
    app.router.add_get("/api/bootstrap", bootstrap)
    app.router.add_get("/api/status", status)
    app.router.add_post("/api/chat", chat_proxy)
    return app


async def _serve():
    global _WEB_RUNNER
    runner = web.AppRunner(create_app(), access_log=None)
    try:
        await runner.setup()
        await web.TCPSite(runner, web_host(), web_port()).start()
    except Exception:
        LOG.exception("Could not start standalone Native LLM Chat on port %d", web_port())
        await runner.cleanup()
        return
    _WEB_RUNNER = runner
    LOG.info("Native LLM standalone web chat: http://%s:%d",
             web_host(), web_port())
    if requires_auth():
        LOG.warning("Standalone chat exposed on LAN: existing Native LLM API key is required")


async def _cleanup(app):
    global _WEB_RUNNER
    if _WEB_RUNNER:
        await _WEB_RUNNER.cleanup()
        _WEB_RUNNER = None


def install():
    """Start separate-port HTTP site when ComfyUI's event loop is ready."""
    global _WEB_SCHEDULED
    if _WEB_SCHEDULED:
        return False
    from server import PromptServer
    server = PromptServer.instance
    if not server:
        return False
    _WEB_SCHEDULED = True
    server.app.on_cleanup.append(_cleanup)
    server.loop.call_soon_threadsafe(lambda: server.loop.create_task(_serve()))
    return True
