/** Small testable conversation helpers, no browser or backend dependencies. */
export function makeConversation(id, model = "") {
  return { id, title: "New conversation", model, system: "", messages: [], updated: Date.now() };
}

export function contextMessages(conversation, maxTurns = 80) {
  const messages = [];
  for (const message of conversation.messages.slice(-256)) {
    if (message.role === "user" && message.status !== "error") {
      const images = Array.isArray(message.images) ? message.images : [];
      if (images.length) {
        messages.push({
          role: "user",
          content: [
            { type: "text", text: message.content || "" },
            ...images.map((img) => ({
              type: "image_url", image_url: { url: img.dataUrl, detail: "high" },
            })),
          ],
        });
      } else {
        messages.push({ role: "user", content: message.content || "" });
      }
    } else if (message.role === "assistant" && message.status === "complete") {
      messages.push({ role: "assistant", content: message.content || "" });
    }
  }
  const trimmed = messages.slice(-maxTurns);
  if (conversation.system?.trim()) {
    trimmed.unshift({ role: "system", content: conversation.system.trim() });
  }
  return trimmed;
}

export function titleFromFirstMessage(text) {
  const title = String(text || "").replace(/\s+/g, " ").trim();
  return title ? title.slice(0, 48) + (title.length > 48 ? "…" : "") : "New conversation";
}

export function serializeConversations(conversations) {
  // Browser storage is opt-in. Image bytes/data URLs and credentials are NEVER
  // written to localStorage or included in export JSON.
  return conversations.map((chat) => ({
    title: chat.title, model: chat.model, system: chat.system,
    updated: chat.updated,
    messages: chat.messages
      .filter((m) => m.role === "user" || m.role === "assistant")
      .map((m) => ({
        role: m.role, content: m.content, reasoning: m.reasoning || "",
        status: m.status === "pending" ? "stopped" : m.status,
        missingImages: !!m.missingImages || !!m.images?.length,
      })),
  }));
}

export function deserializeConversation(source, id) {
  if (!source || typeof source !== "object" || !Array.isArray(source.messages)) {
    throw new Error("Invalid conversation file");
  }
  if (source.messages.length > 256) throw new Error("Conversation contains too many messages");
  const records = source.messages.map((message, i) => {
    if (!message || !["user", "assistant"].includes(message.role) ||
        typeof message.content !== "string" || message.content.length > 250000) {
      throw new Error("Conversation has an invalid message");
    }
    return {
      id: i + 1, role: message.role, content: message.content,
      reasoning: typeof message.reasoning === "string" ? message.reasoning.slice(0, 250000) : "",
      status: ["complete", "stopped", "error"].includes(message.status) ?
        message.status : "complete",
      images: [], missingImages: Boolean(message.missingImages),
    };
  });
  return {
    id, title: typeof source.title === "string" ? source.title.slice(0, 100) : "Imported chat",
    model: typeof source.model === "string" ? source.model.slice(0, 512) : "",
    system: typeof source.system === "string" ? source.system.slice(0, 30000) : "",
    messages: records,
    updated: Number.isFinite(source.updated) ? source.updated : Date.now(),
  };
}

export function countContextImages(messages) {
  return messages.reduce((sum, message) =>
    sum + (Array.isArray(message.content) ?
      message.content.filter((part) => part?.type === "image_url").length : 0), 0);
}

/** Show the backend's real failure in the chat bubble, not a generic label. */
export function visibleMessageText(message) {
  const content = message.content || "";
  if (message.status === "error") {
    const detail = (typeof message.error === "string" && message.error.trim())
      ? message.error.trim() : "No additional error details were returned. Check the ComfyUI console.";
    return (content ? content + "\n\n" : "") + "Generation failed: " + detail;
  }
  if (message.status === "pending" && !content) return "Generating…";
  return content;
}
