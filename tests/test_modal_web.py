"""HTTP integration tests for full chat mounted on ComfyUI's existing port."""
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_native_modal_test"

package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package

settings = types.ModuleType(PACKAGE + ".native_llm_config")
settings.read = lambda: {
    "api_key": "TEST_SECRET_KEY", "model": "test-qwen.safetensors",
    "max_tokens": 512, "temperature": 0.7, "mtp": "auto",
}
settings.MTP = {"auto", "off", "2", "3"}
sys.modules[settings.__name__] = settings

streaming = types.ModuleType(PACKAGE + ".streaming")
streaming.latest_vision_status = lambda: {"stage": "text_only"}
sys.modules[streaming.__name__] = streaming

cache = types.ModuleType(PACKAGE + ".shared_clip_cache")
cache.stats = lambda: {"reused": 1}
sys.modules[cache.__name__] = cache

native_api = types.ModuleType(PACKAGE + ".api")
native_api.models = lambda: ["test-qwen.safetensors"]

async def default_native_chat_handler(request):
    body = await request.json()
    if not isinstance(body.get("messages"), list):
        return web.json_response({"error": {"message": "Invalid messages"}}, status=400)
    return web.json_response({"error": {"message": "Native LLM unavailable"}}, status=503)

native_api.chat_handler = default_native_chat_handler
native_api.error_wrapper = lambda handler: handler

sys.modules[native_api.__name__] = native_api

spec = importlib.util.spec_from_file_location(PACKAGE + ".modal_web", ROOT / "modal_web.py")
modal = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = modal
spec.loader.exec_module(modal)


class ModalWebHTTP(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        routes = web.RouteTableDef()
        modal.add_routes(routes)
        app = web.Application()
        app.add_routes(routes)
        self.server = TestServer(app)
        self.client = TestClient(self.server)
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def test_modal_assets_serve_correct_files_on_comfyui_port(self):
        prefix = modal.PREFIX
        for url, mime, expected in (
            (prefix + "/", "text/html", "<!doctype html>"),
            (prefix + "/app.js", "application/javascript", "consumeChatSSE"),
            (prefix + "/state.mjs", "application/javascript", "contextMessages"),
            (prefix + "/native_llm_sse.mjs", "application/javascript", "createSSEParser"),
            (prefix + "/style.css", "text/css", ".composer-area"),
        ):
            with self.subTest(url=url):
                r = await self.client.get(url)
                self.assertEqual(r.status, 200)
                self.assertIn(mime, r.headers["Content-Type"])
                self.assertIn(expected, await r.text())
                self.assertEqual(r.headers["X-Frame-Options"], "SAMEORIGIN")
                self.assertIn("frame-ancestors 'self'", r.headers["Content-Security-Policy"])
                self.assertNotIn("api_key", r.headers)
        redirected = await self.client.get(prefix, allow_redirects=False)
        self.assertEqual(redirected.status, 302)
        self.assertEqual(redirected.headers["Location"], prefix + "/")
        unknown = await self.client.get(prefix + "/settings.json")
        self.assertEqual(unknown.status, 404)

    async def test_bootstrap_excludes_private_api_key(self):
        r = await self.client.get(modal.PREFIX + "/api/bootstrap")
        self.assertEqual(r.status, 200)
        data = await r.json()
        self.assertEqual(data["models"], ["test-qwen.safetensors"])
        self.assertEqual(data["settings"]["max_tokens"], 512)
        self.assertNotIn("TEST_SECRET_KEY", str(data))

    async def test_same_origin_and_csrf_checks(self):
        url = modal.PREFIX + "/api/chat"
        for headers in (
            {"Origin": "https://other-website.example",
             "X-Native-LLM-Modal": "1"},
            {"Sec-Fetch-Site": "cross-site",
             "X-Native-LLM-Modal": "1"},
            {"Origin": "http://elsewhere.example"},
        ):
            with self.subTest(headers=headers):
                r = await self.client.post(url, json={
                    "model": "test-qwen.safetensors", "messages": []
                }, headers=headers)
                self.assertEqual(r.status, 403)

        r = await self.client.post(url, json={
            "model": "test-qwen.safetensors", "messages": []
        })
        self.assertEqual(r.status, 403)

    async def test_modal_proxy_preserves_image_chat_and_streams(self):
        seen = {}
        async def native_handler(request):
            # The API receives the original body stream, not a re-encoded HTTP
            # round trip, and the actual API key is injected server-side.
            seen["authorization"] = request.headers.get("Authorization")
            seen["body"] = await request.json()
            return web.Response(
                body=b'data: {"choices":[{"delta":{"content":"yes"},"finish_reason":null}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )

        original = native_api.chat_handler
        native_api.chat_handler = native_handler
        try:
            body = {
                "model": "test-qwen.safetensors",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/png;base64,QUJD",
                        "detail": "high",
                    }},
                ]}],
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            response = await self.client.post(
                modal.PREFIX + "/api/chat", json=body,
                headers={"X-Native-LLM-Modal": "1"}
            )
            self.assertEqual(response.status, 200)
            raw = await response.text()
            self.assertIn("data: [DONE]", raw)
            self.assertIn("yes", raw)
            self.assertEqual(seen["authorization"], "Bearer TEST_SECRET_KEY")
            self.assertEqual(seen["body"], body)
            self.assertEqual(response.headers["X-Frame-Options"], "SAMEORIGIN")
        finally:
            native_api.chat_handler = original

    async def test_native_error_response_reaches_modal_unchanged(self):
        async def error_handler(request):
            self.assertEqual(request.headers["Authorization"], "Bearer TEST_SECRET_KEY")
            return web.json_response(
                {"error": {"message": "Selected model CLIP failed validation"}},
                status=422,
            )
        original = native_api.chat_handler
        native_api.chat_handler = error_handler
        try:
            response = await self.client.post(
                modal.PREFIX + "/api/chat", json={"model": "test", "messages": [
                    {"role": "user", "content": "hello"}]},
                headers={"X-Native-LLM-Modal": "1"},
            )
            self.assertEqual(response.status, 422)
            self.assertIn("Selected model CLIP failed validation", await response.text())
        finally:
            native_api.chat_handler = original

    async def test_invalid_request_is_400(self):
        r = await self.client.post(
            modal.PREFIX + "/api/chat", json={"messages": "bad", "model": "test"},
            headers={"X-Native-LLM-Modal": "1"}
        )
        self.assertEqual(r.status, 400)


if __name__ == "__main__":
    unittest.main()
