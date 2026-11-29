"""Integration-style tests for the separate-port HTTP server, no ComfyUI needed."""
import asyncio
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_standalone_web_test_package"

package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package

settings = types.ModuleType(PACKAGE + ".native_llm_config")
settings.read = lambda: {"api_key": "TEST_SECRET_KEY"}
settings.MTP = {"auto", "off", "2", "3"}
sys.modules[settings.__name__] = settings
metrics = types.ModuleType(PACKAGE + ".streaming")
metrics.latest_vision_status = lambda: {"stage": "text_only"}
sys.modules[metrics.__name__] = metrics
cache = types.ModuleType(PACKAGE + ".shared_clip_cache")
cache.stats = lambda: {"reused": 0}
sys.modules[cache.__name__] = cache
native_api = types.ModuleType(PACKAGE + ".api")
native_api.models = lambda: ["test-qwen.safetensors"]
sys.modules[native_api.__name__] = native_api

spec = importlib.util.spec_from_file_location(
    PACKAGE + ".standalone_web", ROOT / "standalone_web.py")
standalone = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = standalone
spec.loader.exec_module(standalone)


class StandaloneWebHTTP(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.patch = patch.dict(os.environ, {"NATIVE_LLM_WEB_HOST": "127.0.0.1"})
        self.patch.start()
        self.app = standalone.create_app()
        self.server = TestServer(self.app)
        self.client = TestClient(self.server)
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        self.patch.stop()

    async def test_html_assets_are_distinct_correct_mime_and_not_index(self):
        for path, mime, proof in (
            ("/", "text/html", "<!doctype html>"),
            ("/app.js", "application/javascript", "consumeChatSSE"),
            ("/state.mjs", "application/javascript", "contextMessages"),
            ("/native_llm_sse.mjs", "application/javascript", "createSSEParser"),
            ("/style.css", "text/css", ".composer-area"),
        ):
            with self.subTest(path=path):
                response = await self.client.get(path)
                self.assertEqual(response.status, 200)
                self.assertIn(mime, response.headers["Content-Type"])
                self.assertIn(proof, await response.text())
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
                self.assertEqual(response.headers["Cache-Control"], "no-store")
        resp = await self.client.get("/secrets.json")
        self.assertEqual(resp.status, 404)

    async def test_local_ping_and_bootstrap_never_return_api_key(self):
        ping = await self.client.get("/api/ping")
        self.assertEqual(ping.status, 200)
        self.assertFalse((await ping.json())["auth_required"])
        bootstrap = await self.client.get("/api/bootstrap")
        self.assertEqual(bootstrap.status, 200)
        body = await bootstrap.json()
        self.assertEqual(body["models"], ["test-qwen.safetensors"])
        self.assertNotIn("api_key", str(body))
        self.assertEqual(body["settings"]["max_tokens"], None)

    async def test_same_origin_and_cross_site_controls(self):
        for headers in (
            {"Origin": "https://not-your-chat.example"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            response = await self.client.get("/api/bootstrap", headers=headers)
            self.assertEqual(response.status, 403)

    async def test_lan_auth_denies_api_access_without_key(self):
        with patch.dict(os.environ, {"NATIVE_LLM_WEB_HOST": "0.0.0.0"}):
            response = await self.client.get("/api/bootstrap")
            self.assertEqual(response.status, 401)
            response = await self.client.get(
                "/api/bootstrap", headers={"X-Native-LLM-Key": "TEST_SECRET_KEY"})
            self.assertEqual(response.status, 200)
            text = await response.text()
            self.assertNotIn("TEST_SECRET_KEY", text)

    async def test_proxy_preserves_multimodal_payload_and_sse(self):
        seen = {}
        async def upstream_chat(request):
            seen["authorization"] = request.headers.get("Authorization")
            seen["body"] = await request.json()
            return web.Response(
                body=b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", upstream_chat)
        upstream_server = TestServer(upstream)
        await upstream_server.start_server()
        original = standalone.backend_url
        standalone.backend_url = lambda: str(upstream_server.make_url("/")).rstrip("/")
        try:
            body = {
                "model": "test-qwen.safetensors",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What is shown?"},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64,QUJD", "detail": "high",
                    }},
                ]}],
            }
            response = await self.client.post("/api/chat", json=body)
            self.assertEqual(response.status, 200)
            text = await response.text()
            self.assertIn("data: [DONE]", text)
            self.assertIn("hello", text)
            self.assertEqual(seen["authorization"], "Bearer TEST_SECRET_KEY")
            self.assertEqual(seen["body"]["messages"], body["messages"])
            self.assertTrue(seen["body"]["stream"])
            self.assertTrue(seen["body"]["stream_options"]["include_usage"])
        finally:
            standalone.backend_url = original
            await upstream_server.close()

    async def test_proxy_rejects_invalid_messages(self):
        response = await self.client.post("/api/chat", json={
            "model": "test", "messages": "not a list",
        })
        self.assertEqual(response.status, 400)


if __name__ == "__main__":
    unittest.main()
