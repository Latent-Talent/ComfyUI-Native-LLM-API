import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  makeConversation, contextMessages, titleFromFirstMessage,
  serializeConversations, deserializeConversation, countContextImages,
  visibleMessageText,
} from "../web_chat/state.mjs";

test("Full chat opens as a ComfyUI modal without removing simple sidebar Chat", () => {
  const sidebar = readFileSync(new URL("../web/native_llm_api.js", import.meta.url), "utf8");
  const chat = readFileSync(new URL("../web/native_llm_chat.js", import.meta.url), "utf8");
  const modal = readFileSync(new URL("../web/native_llm_modal.js", import.meta.url), "utf8");
  const init = readFileSync(new URL("../__init__.py", import.meta.url), "utf8");
  const routes = readFileSync(new URL("../modal_web.py", import.meta.url), "utf8");
  assert.equal((sidebar.match(/registerSidebarTab\s*\(/g) || []).length, 1);
  assert.match(sidebar, /mountChat\(chatPanel, api\)/);
  assert.match(sidebar, /Open full chat/);
  assert.match(chat, /openNativeLLMModal\(\)/);
  assert.match(modal, /role","dialog"/);
  assert.match(modal, /"native-llm-modal-frame"/);
  assert.match(modal, /iframe\.src = "\/native_llm_api\/modal\/"/);
  assert.match(init, /modal_web\.register_routes\(\)/);
  assert.doesNotMatch(init, /standalone_web\.install\(\)/);
  assert.match(routes, /PREFIX = "\/native_llm_api\/modal"/);
  assert.doesNotMatch(routes, /web\.TCPSite|AppRunner/);
});

test("Conversation context includes user, image and system messages in correct order", () => {
  const conv = makeConversation("session", "qwen.safetensors");
  conv.system = "Keep your reply short";
  conv.messages = [
    {role:"user",content:"Describe this",status:"complete",images:[
      {dataUrl:"data:image/png;base64,QUJD",name:"photo.png"}
    ]},
    {role:"assistant",content:"A landscape.",status:"complete",reasoning:""},
    {role:"user",content:"And the colors?",status:"complete"},
    {role:"assistant",content:"Blue",status:"pending"},
  ];
  const context = contextMessages(conv);
  assert.deepEqual(context, [
    {role:"system",content:"Keep your reply short"},
    {role:"user",content:[
      {type:"text",text:"Describe this"},
      {type:"image_url",image_url:{url:"data:image/png;base64,QUJD",detail:"high"}},
    ]},
    {role:"assistant",content:"A landscape."},
    {role:"user",content:"And the colors?"},
  ]);
  assert.equal(countContextImages(context), 1);
});

test("Stopped or errored assistant responses never enter model context", () => {
  const conv = makeConversation("s");
  conv.messages = [
    {role:"user",content:"One",status:"complete"},
    {role:"assistant",content:"Partial",status:"stopped"},
    {role:"user",content:"Two",status:"complete"},
    {role:"assistant",content:"Error",status:"error"},
  ];
  assert.deepEqual(contextMessages(conv), [
    {role:"user",content:"One"},
    {role:"user",content:"Two"},
  ]);
});

test("Conversation export and local browser history NEVER include image bytes", () => {
  const conv = makeConversation("s");
  conv.title = "With image";
  conv.messages = [
    {role:"user",content:"What is this?",status:"complete",
      images:[{dataUrl:"data:image/png;base64,PRIVATE_IMAGE_DATA"}]},
    {role:"assistant",content:"A photo",status:"complete"},
  ];
  const exported = JSON.stringify(serializeConversations([conv]));
  assert.doesNotMatch(exported, /PRIVATE_IMAGE_DATA/);
  assert.doesNotMatch(exported, /data:image/);
  assert.match(exported, /missingImages/);
  const restored = deserializeConversation(JSON.parse(exported)[0], "new");
  assert.equal(restored.messages[0].missingImages, true);
  assert.equal(restored.messages[0].images.length, 0);
  assert.equal(restored.messages[0].content, "What is this?");
  assert.equal(countContextImages(contextMessages(restored)), 0);
});

test("Imported messages are validated and cannot impersonate system messages", () => {
  assert.throws(
    () => deserializeConversation({messages:[{role:"system",content:"evil"}]}, "s"),
    /invalid message/
  );
  assert.throws(
    () => deserializeConversation({messages:"invalid"}, "s"),
    /Invalid conversation/
  );
  const title = titleFromFirstMessage("hello    there\nsecond");
  assert.equal(title, "hello there second");
});

test("Modal chat has an anchored composer and no theme selector", () => {
  const html = readFileSync(new URL("../web_chat/index.html", import.meta.url), "utf8");
  const css = readFileSync(new URL("../web_chat/style.css", import.meta.url), "utf8");
  const client = readFileSync(new URL("../web_chat/app.js", import.meta.url), "utf8");
  const source = readFileSync(new URL("../web/native_llm_modal.js", import.meta.url), "utf8");
  assert.match(html, /id="draft"/);
  assert.match(source, /iframe.src = "\/native_llm_api\/modal\/"/);
  assert.match(html, /id="conversation-list"/);
  assert.match(html, /id="settings-panel"/);
  assert.match(css, /\.messages \{ flex:1 1 0; min-height:0; overflow-y:auto;/);
  assert.match(css, /\.composer-area \{ width:100%; flex:0 0 auto;/);
  assert.doesNotMatch(html, /theme-switcher|theme-picker|theme-toggle/);
  assert.match(client, /consumeChatSSE/);
  assert.match(client, /function regenerate\(/);
  assert.match(client, /function editMessage\(/);
  assert.match(client, /function addImages\(/);
  assert.match(client, /X-Native-LLM-Modal/);
  assert.match(client, /native-llm-close-modal/);
  assert.doesNotMatch(client, /8189/);
});

test("Modal displays real generation failure details inside assistant message", () => {
  const client = readFileSync(new URL("../web_chat/app.js", import.meta.url), "utf8");
  const direct = readFileSync(new URL("../modal_web.py", import.meta.url), "utf8");
  assert.equal(visibleMessageText({
    status:"error", content:"", error:"Native ComfyUI workflow validation failed"
  }), "Generation failed: Native ComfyUI workflow validation failed");
  assert.equal(visibleMessageText({
    status:"error", content:"Partial output", error:"GPU out of memory"
  }), "Partial output\n\nGeneration failed: GPU out of memory");
  assert.equal(visibleMessageText({
    status:"pending", content:""
  }), "Generating…");
  assert.match(client, /reply\.error = String\(error\?\.message/);
  assert.match(client, /visibleMessageText\(message\)/);
  assert.match(direct, /api\.error_wrapper\(api\.chat_handler\)\(native_request\)/);
  assert.doesNotMatch(direct, /ClientSession|backend_url|client\.post/);
});
