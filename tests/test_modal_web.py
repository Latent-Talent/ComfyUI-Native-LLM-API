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

        async def reply(request):
            seen["authorization"] = request.headers.get("Authorization")
            seen["body"] = await request.json()
            return web.Response(
                body=b'data: {"choices":[{"delta":{"content":"yes"},"finish_reason":null}]}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", reply)
        fake_server = TestServer(upstream)
        await fake_server.start_server()
        original = modal.backend_url
        modal.backend_url = lambda: str(fake_server.make_url("/")).rstrip("/")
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
            self.assertEqual(seen["body"]["messages"], body["messages"])
            self.assertTrue(seen["body"]["stream"])
            self.assertTrue(seen["body"]["stream_options"]["include_usage"])
        finally:
            modal.backend_url = original
            await fake_server.close()

    async def test_invalid_request_is_400(self):
        r = await self.client.post(
            modal.PREFIX + "/api/chat", json={"messages": "bad", "model": "test"},
            headers={"X-Native-LLM-Modal": "1"}
        )
        self.assertEqual(r.status, 400)


if __name__ == "__main__":
    unittest.main()
