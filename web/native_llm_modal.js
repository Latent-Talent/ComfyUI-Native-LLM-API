/**
 * Embedded full chat modal. The simple sidebar Chat remains independent.
 * Hiding the dialog retains its iframe and ongoing inference.
 */
let overlay = null;
let iframe = null;
let closeButton = null;
let expandButton = null;
let priorFocus = null;
let priorOverflow = "";

const styles = [
  ".native-llm-modal-backdrop {position:fixed;inset:0;z-index:100000;display:flex;align-items:center;justify-content:center;padding:clamp(8px,2vw,24px);box-sizing:border-box;background:rgba(0,0,0,.72);font-family:system-ui,sans-serif;}",
  ".native-llm-modal-backdrop[hidden] {display:none!important;}",
  ".native-llm-modal-dialog {display:flex;flex-direction:column;min-width:0;min-height:0;width:min(1500px,97vw);height:min(940px,93dvh);max-width:100%;max-height:100%;background:#1b1e22;border:1px solid #4a5260;border-radius:12px;overflow:hidden;box-shadow:0 24px 90px #000b;}",
  ".native-llm-modal-dialog.maximized {width:100%;height:100%;border-radius:7px;}",
  ".native-llm-modal-toolbar {display:flex;flex:0 0 46px;min-height:46px;gap:8px;align-items:center;padding:0 9px 0 17px;background:#282e35;border-bottom:1px solid #414a54;color:#e8eff5;}",
  ".native-llm-modal-title {flex:1;font:600 14px system-ui,sans-serif;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}",
  ".native-llm-modal-subtitle {font:400 11px system-ui,sans-serif;color:#9caab8;margin-left:8px;}",
  ".native-llm-modal-toolbar button {display:grid;place-items:center;width:33px;height:33px;border:1px solid transparent;border-radius:7px;background:transparent;color:#f1f5f9;font:20px system-ui,sans-serif;cursor:pointer;}",
  ".native-llm-modal-toolbar button:hover {background:#3b4550;border-color:#59636d;}",
  ".native-llm-modal-toolbar button:focus-visible {outline:2px solid #93bce8;outline-offset:-2px;}",
  ".native-llm-modal-frame {flex:1 1 0;min-height:0;width:100%;height:100%;border:0;background:#1b1e22;display:block;}",
  "@media(max-width:700px) {.native-llm-modal-backdrop {padding:0;}.native-llm-modal-dialog,.native-llm-modal-dialog.maximized {width:100%;height:100%;border-radius:0;}.native-llm-modal-subtitle {display:none;}}",
].join("\n");

function element(tag, parent, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  parent?.append(node);
  return node;
}

function close() {
  if (!overlay || overlay.hidden) return;
  overlay.hidden = true;
  // iframe is hidden, never unmounted: memory history and streaming survive.
  document.body.style.overflow = priorOverflow;
  if (priorFocus?.isConnected && typeof priorFocus.focus === "function") priorFocus.focus();
  priorFocus = null;
}

function initialize() {
  if (overlay) return;
  element("style",document.head).textContent = styles;
  overlay = element("div",document.body,"native-llm-modal-backdrop");
  overlay.hidden = true;
  const dialog = element("section",overlay,"native-llm-modal-dialog");
  dialog.setAttribute("role","dialog");
  dialog.setAttribute("aria-modal","true");
  dialog.setAttribute("aria-label","Native LLM full chat");
  const bar = element("div",dialog,"native-llm-modal-toolbar");
  const title = element("div",bar,"native-llm-modal-title","Native LLM Chat");
  element("span",title,"native-llm-modal-subtitle","Full conversation workspace");
  expandButton = element("button",bar,"","□");
  expandButton.type = "button";
  expandButton.title = "Maximize / restore";
  expandButton.setAttribute("aria-label","Maximize chat");
  expandButton.onclick = () => {
    const large = dialog.classList.toggle("maximized");
    expandButton.textContent = large ? "❐" : "□";
    expandButton.setAttribute("aria-label",large ? "Restore chat size" : "Maximize chat");
  };
  closeButton = element("button",bar,"","×");
  closeButton.type = "button";
  closeButton.setAttribute("aria-label","Close full chat");
  closeButton.title = "Close chat — conversations remain in memory";
  closeButton.onclick = close;
  iframe = element("iframe",dialog,"native-llm-modal-frame");
  iframe.title = "Native LLM full chat";
  iframe.referrerPolicy = "no-referrer";
  iframe.src = "/native_llm_api/modal/";
  overlay.addEventListener("mousedown",(event) => {
    if (event.target === overlay) close();
  });
  document.addEventListener("keydown",(event) => {
    if (overlay.hidden) return;
    if (event.key === "Escape") {
      event.stopPropagation();
      close();
    }
  },true);
  window.addEventListener("message",(event) => {
    if (event.origin !== window.location.origin || event.source !== iframe?.contentWindow) return;
    if (event.data?.type === "native-llm-close-modal") close();
  });
}

export function openNativeLLMModal() {
  initialize();
  if (!overlay.hidden) return;
  priorFocus = document.activeElement;
  priorOverflow = document.body.style.overflow;
  document.body.style.overflow = "hidden";
  overlay.hidden = false;
  closeButton.focus();
}

export function isNativeLLMModalOpen() {
  return Boolean(overlay && !overlay.hidden);
}
