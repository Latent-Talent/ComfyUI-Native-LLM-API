import { consumeChatSSE } from "./native_llm_sse.mjs";
import {
  makeConversation, contextMessages, titleFromFirstMessage,
  serializeConversations, deserializeConversation, countContextImages,
  visibleMessageText
} from "./state.mjs";

const $ = (id) => document.getElementById(id);
const KEY_SAVE = "native_llm_web_chat_save_v1";
const KEY_CHATS = "native_llm_web_chat_history_v1";
const FIELDS = {
  "temperature":"temperature", "max-tokens":"max_tokens",
  "top-p":"top_p", "top-k":"top_k", "min-p":"min_p",
  "repetition-penalty":"repetition_penalty", "mtp":"mtp", "thinking":"thinking"
};
const RANGES = {
  temperature:[0,2], max_tokens:[1,32768], top_p:[0,1],
  top_k:[0,1000], min_p:[0,1], repetition_penalty:[0,5]
};
const state = {
  chats:[], active:"", models:[], settings:{}, defaults:{}, mtpOptions:[],
  busy:false, controller:null, activeReply:null, online:false, apiKey:"",
  authRequired:false, pendingImages:[], saveLocally:false, status:"Connecting…",
  failure:false, usage:null, settingsOpen:false, historyOpen:false
};
let renderedKey = "";
let nodes = new Map();
let toastTimer;

const uid = () => (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") ? globalThis.crypto.randomUUID() :
  Date.now().toString(36) + Math.random().toString(36).slice(2);
function el(tag, parent, className, label) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (label !== undefined) element.textContent = label;
  if (parent) parent.append(element);
  return element;
}
function chat() { return state.chats.find((item) => item.id === state.active); }
function ensureChat() {
  if (chat()) return chat();
  const entry = makeConversation(uid(), state.models[0] || "");
  state.chats.unshift(entry);
  state.active = entry.id;
  return entry;
}
function toast(message) {
  const item = $("toast");
  item.textContent = message;
  item.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { item.hidden = true; }, 3500);
}
function setStatus(message, failure=false) {
  state.status = message; state.failure = failure;
  $("status").textContent = message;
  $("status").className = failure ? "failure" : "";
  $("connection").className = "connection " + (state.online ? "online" : "offline");
  $("connection-text").textContent = state.online ? "Connected" : "Disconnected";
}
function readStorage() {
  try {
    state.saveLocally = localStorage.getItem(KEY_SAVE) === "yes";
    if (!state.saveLocally) return;
    const saved = JSON.parse(localStorage.getItem(KEY_CHATS) || "[]");
    if (Array.isArray(saved)) {
      state.chats = saved.slice(0,75).map((c) => deserializeConversation(c,uid()));
    }
  } catch { state.chats = []; state.saveLocally = false; }
}
function persist() {
  if (!state.saveLocally) return;
  try {
    localStorage.setItem(KEY_CHATS,
      JSON.stringify(serializeConversations(state.chats.slice(0,75))));
  } catch {
    state.saveLocally = false;
    $("save-locally").checked = false;
    try { localStorage.removeItem(KEY_CHATS); localStorage.removeItem(KEY_SAVE); } catch {}
    toast("Browser storage full: conversations remain in memory only.");
  }
}
function resetMessageDOM() { renderedKey = ""; nodes = new Map(); }
function chooseChat(id) {
  if (state.busy) return toast("Stop the current generation first.");
  if (!state.chats.some((c) => c.id === id)) return;
  state.active = id; state.usage = null; state.pendingImages = [];
  resetMessageDOM(); render(); closePanels();
}
function newChat() {
  if (state.busy) return toast("Stop generation first.");
  const entry = makeConversation(uid(), chat()?.model || state.defaults.model || state.models[0] || "");
  state.chats.unshift(entry); state.active = entry.id;
  state.usage = null; state.pendingImages = [];
  resetMessageDOM(); persist(); render(); closePanels(); $("draft").focus();
}
function removeChat(id) {
  if (state.busy) return toast("Stop generation first.");
  const target = state.chats.find((c) => c.id === id);
  if (!target || !confirm('Delete "' + target.title + '"?')) return;
  state.chats = state.chats.filter((c) => c.id !== id);
  if (id === state.active) {
    state.active = state.chats[0]?.id || "";
    ensureChat(); resetMessageDOM();
  }
  persist(); render();
}
function renameChat(id) {
  if (state.busy) return;
  const target = state.chats.find((c) => c.id === id);
  if (!target) return;
  const answer = prompt("Conversation name", target.title);
  if (answer === null) return;
  const title = answer.replace(/\s+/g," ").trim().slice(0,100);
  if (!title) return;
  target.title = title; target.updated = Date.now();
  persist(); drawHistory();
}
function drawHistory() {
  const list = $("conversation-list"); list.textContent = "";
  for (const item of [...state.chats].sort((a,b) => b.updated - a.updated)) {
    const row = el("div",list,"conversation-item" + (item.id === state.active ? " active" : ""));
    const button = el("button",row,"conversation-name",item.title);
    button.title = item.title;
    button.onclick = () => chooseChat(item.id);
    const rename = el("button",row,"small-action","✎");
    rename.title = "Rename conversation";
    rename.setAttribute("aria-label","Rename " + item.title);
    rename.onclick = () => renameChat(item.id);
    const remove = el("button",row,"small-action","×");
    remove.title = "Delete conversation";
    remove.setAttribute("aria-label","Delete " + item.title);
    remove.onclick = () => removeChat(item.id);
  }
}
function atBottom() {
  const area = $("messages");
  return area.scrollHeight - area.scrollTop - area.clientHeight < 110;
}
function buildRow(item) {
  const wrap = el("article",$("messages"),"message " + item.role);
  const head = el("div",wrap,"message-head");
  el("span",head,"avatar",item.role === "user" ? "U" : "N");
  el("span",head,"message-name",item.role === "user" ? "You" : "Assistant");
  const body = el("div",wrap,"message-body");
  const details = el("details",body,"message-details");
  el("summary",details,"","Reasoning");
  const reasoning = el("div",details,"reasoning-text");
  details.hidden = true;
  if (item.images?.length || item.missingImages) {
    const photos = el("div",body,"message-images");
    for (const image of item.images || []) {
      const img = el("img",photos);
      img.src = image.dataUrl;
      img.alt = image.name || "Attached image";
      img.loading = "lazy";
    }
    if (item.missingImages) {
      el("span",photos,"missing-image",
        "Image not saved. Only the text of this message remains.");
    }
  }
  const content = el("div",body,"message-text");
  const actions = el("div",wrap,"message-actions");
  const copy = el("button",actions,"","Copy");
  copy.onclick = async () => {
    try { await navigator.clipboard.writeText(item.content || ""); toast("Copied"); }
    catch { toast("Clipboard unavailable"); }
  };
  const action = el("button",actions,"",
    item.role === "user" ? "Edit" : "Regenerate");
  action.onclick = () => item.role === "user" ? editMessage(item.id) : regenerate(item.id);
  return { wrap, content, details, reasoning, action };
}
function drawMessages() {
  const current = ensureChat();
  const area = $("messages");
  const key = current.id + ":" + current.messages.map((m) => m.id).join(",");
  const stick = atBottom();
  if (key !== renderedKey) {
    area.textContent = ""; nodes.clear(); renderedKey = key;
    if (!current.messages.length) {
      const welcome = el("div",area,"welcome");
      el("div",welcome,"welcome-symbol","N");
      el("h1",welcome,"","Start a conversation");
      el("p",welcome,"","Chat with your local ComfyUI model through the OpenAI-compatible API.");
    }
    for (const message of current.messages) nodes.set(message.id,buildRow(message));
  }
  for (const message of current.messages) {
    const entry = nodes.get(message.id); if (!entry) continue;
    // Failure details belong with the assistant message, not only in the
    // bottom status bar (which may be off-screen in a large modal).
    const shown = visibleMessageText(message);
    if (entry.content.textContent !== shown) entry.content.textContent = shown;
    entry.details.hidden = !message.reasoning;
    if (message.reasoning && entry.reasoning.textContent !== message.reasoning) {
      entry.reasoning.textContent = message.reasoning;
    }
    entry.wrap.className = "message " + message.role + " " + (message.status || "");
    entry.action.disabled = state.busy;
  }
  if (stick) area.scrollTop = area.scrollHeight;
}
function editMessage(id) {
  if (state.busy) return;
  const current = chat();
  const index = current.messages.findIndex((m) => m.id === id);
  if (index < 0 || current.messages[index].role !== "user") return;
  const item = current.messages[index];
  const row = nodes.get(id);
  row.content.hidden = true;
  const textarea = el("textarea",row.wrap);
  textarea.value = item.content;
  textarea.rows = 4;
  textarea.style.cssText = "margin:8px 0 4px 35px;width:calc(100% - 35px);min-height:90px;background:#242a31;color:white;border:1px solid #7993ad;border-radius:8px;padding:10px;resize:vertical";
  const actions = el("div",row.wrap,"message-actions");
  const save = el("button",actions,"","Save & regenerate");
  const cancel = el("button",actions,"","Cancel");
  const close = () => { textarea.remove(); actions.remove(); row.content.hidden = false; };
  cancel.onclick = close;
  save.onclick = () => {
    const updated = textarea.value.trim();
    if (!updated && !item.images?.length) return toast("Message cannot be empty.");
    if (index < current.messages.length - 2 &&
        !confirm("Later messages will be discarded. Continue?")) return;
    item.content = updated;
    current.messages.splice(index + 1);
    if (index === 0) current.title = titleFromFirstMessage(updated);
    current.updated = Date.now();
    close(); resetMessageDOM(); persist(); render(); generateReply();
  };
  textarea.focus();
}
function regenerate(id) {
  if (state.busy) return;
  const current = chat();
  const index = current.messages.findIndex((m) => m.id === id);
  if (index < 1 || current.messages[index].role !== "assistant") return;
  if (index < current.messages.length - 1 &&
      !confirm("Later messages will be discarded. Continue?")) return;
  current.messages.splice(index);
  current.updated = Date.now();
  resetMessageDOM(); persist(); render(); generateReply();
}
function drawModel() {
  const select = $("model");
  const signature = state.models.join("\0");
  if (select.dataset.signature !== signature) {
    select.textContent = "";
    for (const name of state.models) el("option",select,"",name).value = name;
    if (!state.models.length) el("option",select,"","No models found").value = "";
    select.dataset.signature = signature;
  }
  const current = ensureChat();
  if (!state.models.includes(current.model)) {
    current.model = state.models.includes(state.defaults.model) ?
      state.defaults.model : (state.models[0] || "");
  }
  select.value = current.model;
  select.disabled = state.busy || !state.models.length;
  $("refresh-models").disabled = state.busy;
}
function drawAttachments() {
  const tray = $("attachments"); tray.textContent = "";
  tray.hidden = state.pendingImages.length === 0;
  state.pendingImages.forEach((image,index) => {
    const wrap = el("div",tray,"attached");
    const thumb = el("img",wrap);
    thumb.src = image.dataUrl; thumb.alt = image.name;
    const remove = el("button",wrap,"","×");
    remove.title = "Remove " + image.name;
    remove.onclick = () => {
      state.pendingImages.splice(index,1);
      drawAttachments(); drawControls();
    };
  });
}
function drawControls() {
  $("send").hidden = state.busy;
  $("stop").hidden = !state.busy;
  $("send").disabled = !state.online || !chat()?.model ||
    (!$("draft").value.trim() && !state.pendingImages.length);
  $("stop").disabled = !state.controller || state.controller.signal.aborted;
  $("attach").disabled = state.busy;
  $("draft").disabled = state.busy;
  $("new-chat").disabled = state.busy;
  $("system-prompt").disabled = state.busy;
  $("usage").textContent = state.usage ?
    String(state.usage.prompt_tokens ?? "–") + " in · " +
    String(state.usage.completion_tokens ?? "–") + " out" : "";
  setStatus(state.status,state.failure);
}
function render() {
  ensureChat(); drawHistory(); drawModel(); drawMessages();
  drawAttachments();
  if (document.activeElement !== $("system-prompt")) {
    $("system-prompt").value = chat().system || "";
  }
  $("save-locally").checked = state.saveLocally;
  drawControls();
}
function generationOptions() {
  const options = {};
  for (const [key,range] of Object.entries(RANGES)) {
    const value = Number(state.settings[key]);
    if (!Number.isFinite(value) || value < range[0] || value > range[1]) {
      throw new Error("Invalid " + key.replaceAll("_"," ") + " setting");
    }
    options[key] = ["top_k","max_tokens"].includes(key) ? Math.trunc(value) : value;
  }
  options.mtp = state.settings.mtp || "auto";
  options.thinking = Boolean(state.settings.thinking);
  return options;
}
async function request(path,options={}) {
  const headers = new Headers(options.headers || {});
  if (state.authRequired && state.apiKey) {
    headers.set("X-Native-LLM-Key",state.apiKey);
  }
  if (options.method?.toUpperCase() === "POST") headers.set("X-Native-LLM-Modal", "1");
  return fetch("/native_llm_api/modal" + path,{
    ...options,headers,credentials:"same-origin",cache:"no-store"
  });
}
async function jsonRequest(path) {
  const response = await request(path);
  let payload;
  try { payload = await response.json(); }
  catch { throw new Error("Invalid response from server"); }
  if (!response.ok) {
    throw new Error(typeof payload.error === "string" ? payload.error :
      payload.error?.message || "HTTP " + response.status);
  }
  return payload;
}
function bindSettingsInputs() {
  for (const [id,key] of Object.entries(FIELDS)) {
    const field = $(id);
    if (id === "mtp") {
      field.textContent = "";
      for (const name of state.mtpOptions) el("option",field,"",name).value = name;
    }
    if (field.type === "checkbox") field.checked = !!state.settings[key];
    else field.value = state.settings[key] ?? "";
  }
}
async function refreshModels() {
  setStatus("Refreshing models…");
  try {
    const data = await jsonRequest("/api/bootstrap");
    state.online = true;
    state.models = Array.isArray(data.models) ? data.models : [];
    if (!Object.keys(state.defaults).length) {
      state.defaults = {...data.settings};
      state.settings = {
        temperature:.7,max_tokens:512,top_p:.95,top_k:64,
        min_p:.05,repetition_penalty:1.05,mtp:"auto",thinking:false,
        ...data.settings
      };
      state.mtpOptions = data.mtp_options || ["auto","off","2","3","4","5"];
      bindSettingsInputs();
    }
    setStatus(state.models.length ? "Ready" : "No text encoder models installed",!state.models.length);
    render();
  } catch(error) {
    state.online = false;
    setStatus(error?.message || "Native API unavailable",true);
    drawControls();
    if (state.authRequired) showSettings(true);
  }
}
function generateReply() {
  const current = chat();
  if (state.busy || !current?.model || !state.online) return false;
  let messages,opts;
  try {
    messages = contextMessages(current);
    opts = generationOptions();
    if (!messages.some((m) => m.role === "user")) throw new Error("No user message");
    if (countContextImages(messages) > 8) throw new Error("Maximum eight contextual images");
  } catch(error) { setStatus(error.message,true); return false; }
  const reply = { id:uid(),role:"assistant",content:"",reasoning:"",status:"pending",images:[] };
  current.messages.push(reply); current.updated = Date.now();
  const controller = new AbortController();
  state.busy = true; state.controller = controller; state.activeReply = reply;
  state.usage = null; setStatus("Generating…"); render();
  (async () => {
    try {
      const response = await request("/api/chat",{
        method:"POST",signal:controller.signal,
        headers:{"Content-Type":"application/json"},
        body:JSON.stringify({model:current.model,messages,stream:true,...opts})
      });
      await consumeChatSSE(response,{
        signal:controller.signal,
        onDelta({content,reasoning}) {
          if (state.activeReply !== reply) return;
          reply.content += content; reply.reasoning += reasoning;
          drawMessages();
        },
        onUsage(usage) {
          if (state.activeReply === reply) {
            state.usage = usage; drawControls();
          }
        }
      });
      reply.status = "complete"; setStatus("Ready");
    } catch(error) {
      if (controller.signal.aborted || error?.name === "AbortError") {
        reply.status = "stopped"; setStatus("Stopped");
      } else {
        reply.status = "error";
        reply.error = String(error?.message || "Unknown server error");
        setStatus(reply.error, true);
      }
    } finally {
      state.busy = false; state.controller = null; state.activeReply = null;
      current.updated = Date.now(); persist(); render();
    }
  })();
  return true;
}
function sendMessage() {
  if (state.busy) return;
  const value = $("draft").value.trim();
  if (!value && !state.pendingImages.length) return;
  const current = chat();
  const images = state.pendingImages;
  current.messages.push({
    id:uid(),role:"user",content:value,images,status:"complete"
  });
  if (current.messages.filter((m) => m.role === "user").length === 1) {
    current.title = titleFromFirstMessage(value || images[0]?.name);
  }
  current.updated = Date.now();
  $("draft").value = ""; state.pendingImages = [];
  persist(); resetMessageDOM(); render();
  if (!generateReply()) {
    current.messages.pop(); $("draft").value = value;
    state.pendingImages = images; resetMessageDOM(); persist(); render();
  }
}
function stopGeneration() {
  if (!state.controller || state.controller.signal.aborted) return;
  setStatus("Stopping…");
  state.controller.abort(); drawControls();
}
async function addImages(files) {
  if (!files?.length || state.busy) return;
  if (state.pendingImages.length + files.length > 8) return toast("Maximum eight images");
  try {
    for (const file of files) {
      if (!["image/png","image/jpeg","image/webp"].includes(file.type)) {
        throw new Error("Only JPEG, PNG and WebP images are supported");
      }
      if (file.size > 12*1024*1024) throw new Error("Image exceeds 12 MiB");
      if (state.pendingImages.reduce((x,f) => x+f.bytes,0)+file.size > 32*1024*1024) {
        throw new Error("Images exceed 32 MiB combined");
      }
      const dataUrl = await new Promise((resolve,reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Could not read image"));
        reader.readAsDataURL(file);
      });
      if (typeof dataUrl !== "string" || !dataUrl.startsWith("data:image/")) {
        throw new Error("Invalid image");
      }
      state.pendingImages.push({name:file.name,bytes:file.size,dataUrl});
    }
  } catch(error) { toast(error.message); }
  drawAttachments(); drawControls();
}
function setPanel(panel,open) {
  if (panel === "settings") state.settingsOpen = open;
  if (panel === "history") state.historyOpen = open;
  $("settings-panel").hidden = !state.settingsOpen;
  $("settings-toggle").setAttribute("aria-expanded",String(state.settingsOpen));
  $("history-panel").classList.toggle("is-open",state.historyOpen);
  $("overlay").hidden = (!state.settingsOpen && !state.historyOpen) ||
    (window.innerWidth > 1100 && state.settingsOpen) ||
    (window.innerWidth > 750 && state.historyOpen && !state.settingsOpen);
}
const showSettings = (open) => setPanel("settings",open);
function closePanels() { setPanel("settings",false); setPanel("history",false); }
function exportChat() {
  const current = chat();
  const json = JSON.stringify(serializeConversations([current])[0],null,2);
  const blob = new Blob([json],{type:"application/json"});
  const link = el("a",document.body);
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = (current.title.replace(/[^a-z0-9 _-]/gi,"").trim() || "conversation").slice(0,55)+".json";
  link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}
async function importChat(file) {
  if (!file || state.busy) return;
  if (file.size > 2*1024*1024) return toast("Import must be smaller than 2 MiB");
  try {
    const entry = deserializeConversation(JSON.parse(await file.text()),uid());
    state.chats.unshift(entry); state.active = entry.id;
    state.usage = null; resetMessageDOM(); persist(); render();
    toast("Conversation imported");
  } catch(error) { toast(error.message || "Invalid chat file"); }
}
function wireEvents() {
  $("new-chat").onclick = newChat;
  $("model").onchange = () => {
    chat().model = $("model").value; chat().updated = Date.now();
    persist(); render();
  };
  $("refresh-models").onclick = refreshModels;
  $("draft").oninput = drawControls;
  $("draft").onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault(); if (!state.busy) sendMessage();
    }
  };
  $("send").onclick = sendMessage;
  $("stop").onclick = stopGeneration;
  $("attach").onclick = () => $("image-file").click();
  $("image-file").onchange = async () => {
    await addImages($("image-file").files);
    $("image-file").value = "";
  };
  $("settings-toggle").onclick = () => showSettings(!state.settingsOpen);
  $("close-settings").onclick = () => showSettings(false);
  $("open-history").onclick = () => setPanel("history",true);
  $("close-history").onclick = () => setPanel("history",false);
  $("overlay").onclick = closePanels;
  $("system-prompt").oninput = () => {
    if (!state.busy) { chat().system = $("system-prompt").value; persist(); }
  };
  for (const [id,key] of Object.entries(FIELDS)) {
    $(id).onchange = () => {
      const input = $(id);
      state.settings[key] = input.type === "checkbox" ? input.checked :
        input.type === "number" ? Number(input.value) : input.value;
    };
  }
  $("reset-sampling").onclick = () => {
    state.settings = {...state.defaults}; bindSettingsInputs(); toast("Settings reset");
  };
  $("save-locally").onchange = () => {
    state.saveLocally = $("save-locally").checked;
    try {
      localStorage.setItem(KEY_SAVE,state.saveLocally ? "yes" : "no");
      if (state.saveLocally) persist();
      else localStorage.removeItem(KEY_CHATS);
    } catch {
      state.saveLocally = false; $("save-locally").checked = false;
      toast("Browser storage unavailable");
    }
  };
  $("clear-all").onclick = () => {
    if (state.busy) return toast("Stop generation first.");
    if (!confirm("Clear all conversations and saved browser history?")) return;
    state.chats = []; state.active = ""; state.usage = null;
    try { localStorage.removeItem(KEY_CHATS); } catch {}
    ensureChat(); resetMessageDOM(); render(); toast("All conversations cleared");
  };
  $("export-chat").onclick = exportChat;
  $("import-chat").onclick = () => $("import-file").click();
  $("import-file").onchange = async () => {
    await importChat($("import-file").files?.[0]);
    $("import-file").value = "";
  };
  $("connect").onclick = async () => {
    state.apiKey = $("connection-key").value.trim();
    if (!state.apiKey) return toast("Enter the Native LLM API key.");
    await refreshModels();
    if (state.online) {
      $("connection-key").value = ""; showSettings(false);
    }
  };
  window.addEventListener("resize",() => setPanel("settings",state.settingsOpen));
  window.addEventListener("keydown",(event) => {
    // Escape closes the parent ComfyUI modal, including when focus is in
    // this iframe. Preserve the draft and any in-flight generation.
    if (event.key === "Escape" && !state.settingsOpen && !state.historyOpen) {
      window.parent.postMessage({type:"native-llm-close-modal"},window.location.origin);
    } else if (event.key === "Escape") {
      closePanels();
    }
  });
}
async function init() {
  readStorage(); ensureChat(); wireEvents(); render();
  try {
    const ping = await jsonRequest("/api/ping");
    state.authRequired = !!ping.auth_required;
    $("connection-key").hidden = !state.authRequired;
    $("connection-key-label").hidden = !state.authRequired;
    $("connect").hidden = !state.authRequired;
    if (state.authRequired) {
      $("connection-help").textContent =
        "LAN access requires the existing API key. It remains in this tab's memory only.";
      showSettings(true);
    }
    await refreshModels();
  } catch(error) {
    state.online = false;
    setStatus("Standalone server unavailable: "+error.message,true);
    drawControls();
  }
}
init();
