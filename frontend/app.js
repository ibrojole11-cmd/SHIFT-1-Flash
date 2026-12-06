(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);
  const state = {
    apiUrl: (localStorage.getItem("shift1.apiUrl") || location.origin).replace(/\/$/, ""),
    apiKey: localStorage.getItem("shift1.apiKey") || "",
    conversationId: null,
    conversations: [],
    model: null,
    settings: {temperature: 0.8, top_p: 0.9, top_k: 50, repetition_penalty: 1.05, max_new_tokens: 256, stop_sequences: []},
    controller: null,
    busy: false,
  };
  const list = $("#message-list");
  const viewport = $("#chat-viewport");
  const input = $("#message-input");

  function apiHeaders(json = true) {
    const headers = {};
    if (json) headers["Content-Type"] = "application/json";
    if (state.apiKey) headers.Authorization = `Bearer ${state.apiKey}`;
    return headers;
  }
  async function api(path, options = {}) {
    const response = await fetch(`${state.apiUrl}${path}`, {...options, headers: {...apiHeaders(options.body !== undefined), ...(options.headers || {})}});
    if (!response.ok) {
      let message = `${response.status} ${response.statusText}`;
      try { const payload = await response.json(); message = payload.detail?.message || payload.detail || payload.error || message; } catch (_) {}
      throw new Error(typeof message === "string" ? message : JSON.stringify(message));
    }
    if (response.status === 204) return null;
    return response;
  }
  function toast(message) {
    const element = $("#toast"); element.textContent = message; element.classList.add("show");
    clearTimeout(toast.timer); toast.timer = setTimeout(() => element.classList.remove("show"), 2500);
  }
  function showModal(id) { $(`#${id}`).classList.remove("hidden"); }
  function hideModal(id) { $(`#${id}`).classList.add("hidden"); }
  function showWelcome(show) { $("#welcome").classList.toggle("hidden", !show); }
  function scrollToBottom() { viewport.scrollTop = viewport.scrollHeight; }
  function formatDate(value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "" : date.toLocaleString([], {month:"short", day:"numeric", hour:"numeric", minute:"2-digit"});
  }
  function safeMarkdown(text) {
    if (!window.marked || !window.DOMPurify) return null;
    marked.setOptions({gfm:true, breaks:true});
    return DOMPurify.sanitize(marked.parse(text));
  }
  function decorateCode(container) {
    container.querySelectorAll("pre").forEach(pre => {
      const code = pre.querySelector("code");
      const wrap = document.createElement("div"); wrap.className = "code-wrap";
      const toolbar = document.createElement("div"); toolbar.className = "code-toolbar";
      const language = code?.className.match(/language-([\w+-]+)/)?.[1] || "code";
      const label = document.createElement("span"); label.textContent = language;
      const copy = document.createElement("button"); copy.type = "button"; copy.textContent = "Copy code";
      copy.addEventListener("click", async () => {
        try { await navigator.clipboard.writeText(code?.textContent || pre.textContent || ""); copy.textContent = "Copied"; setTimeout(() => copy.textContent = "Copy code", 1200); }
        catch (_) { toast("Clipboard access is unavailable"); }
      });
      toolbar.append(label, copy); pre.replaceWith(wrap); wrap.append(toolbar, pre);
      if (window.hljs && code) { try { hljs.highlightElement(code); } catch (_) {} }
    });
    if (window.renderMathInElement) {
      try { renderMathInElement(container, {delimiters:[{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false},{left:"\\[",right:"\\]",display:true},{left:"\\(",right:"\\)",display:false}], throwOnError:false}); } catch (_) {}
    }
  }
  function setContent(element, text, markdown = true) {
    const html = markdown ? safeMarkdown(text) : null;
    if (html !== null) { element.innerHTML = html; decorateCode(element); }
    else element.textContent = text;
  }
  function makeMessage(role, content = "", persist = true) {
    const article = document.createElement("article"); article.className = `message ${role}`;
    const avatar = document.createElement("div"); avatar.className = "message-avatar"; avatar.textContent = role === "user" ? "Y" : "S";
    const body = document.createElement("div"); body.className = "message-body";
    const contentBox = document.createElement("div"); contentBox.className = "message-content";
    if (role === "user") contentBox.textContent = content;
    else setContent(contentBox, content);
    body.append(contentBox);
    if (role === "assistant" && persist) {
      const actions = document.createElement("div"); actions.className = "message-actions";
      const copy = document.createElement("button"); copy.type = "button"; copy.textContent = "Copy";
      copy.addEventListener("click", async () => { try { await navigator.clipboard.writeText(content); toast("Response copied"); } catch (_) { toast("Clipboard access is unavailable"); } });
      actions.append(copy);
      body.append(actions);
    }
    article.append(avatar, body); list.append(article); showWelcome(false); scrollToBottom();
    return {article, contentBox};
  }
  function renderConversation(conversation) {
    list.replaceChildren();
    for (const message of conversation.messages || []) {
      const item = makeMessage(message.role, message.content, message.role === "assistant");
      if (message.role === "assistant") item.article.title = formatDate(message.created_at);
    }
    const last = list.lastElementChild;
    if (last?.classList.contains("assistant")) {
      const body = last.querySelector(".message-body"); const actions = body.querySelector(".message-actions");
      const regen = document.createElement("button"); regen.type = "button"; regen.textContent = "Regenerate";
      regen.addEventListener("click", () => regenerate(last)); actions?.append(regen);
    }
    showWelcome(!(conversation.messages || []).length); scrollToBottom();
  }
  async function refreshConversations() {
    try {
      const response = await api("/conversations"); state.conversations = await response.json();
      drawConversationList();
    } catch (error) { console.warn("Conversation history unavailable", error); }
  }
  function drawConversationList() {
    const nav = $("#conversation-list"); nav.replaceChildren();
    for (const conversation of state.conversations) {
      const row = document.createElement("div"); row.className = `conversation-row${conversation.id === state.conversationId ? " active" : ""}`;
      const title = document.createElement("button"); title.className = "conversation-title"; title.type = "button"; title.textContent = conversation.title; title.title = `${conversation.title}\n${formatDate(conversation.updated_at)}`;
      title.addEventListener("click", () => selectConversation(conversation.id));
      const tools = document.createElement("div"); tools.className = "conversation-tools";
      const rename = document.createElement("button"); rename.type = "button"; rename.textContent = "···"; rename.setAttribute("aria-label", "Rename conversation");
      rename.addEventListener("click", async event => { event.stopPropagation(); const value = prompt("Rename conversation", conversation.title); if (!value?.trim()) return; try { await api(`/conversations/${conversation.id}`, {method:"PATCH", body:JSON.stringify({title:value.trim()})}); await refreshConversations(); } catch (error) { toast(error.message); } });
      const remove = document.createElement("button"); remove.type = "button"; remove.textContent = "×"; remove.setAttribute("aria-label", "Delete conversation");
      remove.addEventListener("click", async event => { event.stopPropagation(); try { await api(`/conversations/${conversation.id}`, {method:"DELETE"}); if (state.conversationId === conversation.id) await newConversation(); await refreshConversations(); } catch (error) { toast(error.message); } });
      tools.append(rename, remove); row.append(title, tools); nav.append(row);
    }
  }
  async function newConversation() {
    try {
      const response = await api("/conversations", {method:"POST", body:JSON.stringify({})});
      const conversation = await response.json(); state.conversationId = conversation.id;
      list.replaceChildren(); showWelcome(true); input.focus(); drawConversationList(); await refreshConversations();
      $("#sidebar").classList.remove("open");
    } catch (error) { toast(`Could not create chat: ${error.message}`); }
  }
  async function selectConversation(id) {
    try {
      const response = await api(`/conversations/${id}`); const conversation = await response.json();
      state.conversationId = id; drawConversationList(); renderConversation(conversation); $("#sidebar").classList.remove("open");
    } catch (error) { toast(error.message); }
  }
  function requestBody(promptText) { return JSON.stringify({prompt:promptText, ...state.settings}); }
  async function consumeStream(response, target, signal) {
    if (!response.body) throw new Error("Streaming is unavailable in this browser");
    const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ""; let complete = "";
    while (true) {
      if (signal?.aborted) break;
      const {value, done} = await reader.read(); if (done) break;
      buffer += decoder.decode(value, {stream:true});
      const events = buffer.split("\n\n"); buffer = events.pop() || "";
      for (const event of events) {
        const dataLine = event.split("\n").find(line => line.startsWith("data: "));
        if (!dataLine) continue;
        const data = dataLine.slice(6); if (data === "[DONE]") continue;
        let payload; try { payload = JSON.parse(data); } catch (_) { continue; }
        if (typeof payload.delta === "string") complete += payload.delta;
        else if (typeof payload.text === "string") complete = payload.text;
        target.textContent = complete; scrollToBottom();
      }
    }
    setContent(target, complete);
    return complete;
  }
  function setBusy(busy) {
    state.busy = busy; $("#send-button").disabled = busy; $("#stop-generation").classList.toggle("hidden", !busy);
    $("#send-button").classList.toggle("hidden", busy);
  }
  async function sendMessage(text = input.value.trim()) {
    if (!text || state.busy) return;
    if (!state.conversationId) {
      try {
        const response = await api("/conversations", {method:"POST", body:JSON.stringify({})});
        const created = await response.json(); state.conversationId = created.id;
      } catch (error) { toast(`Could not create chat: ${error.message}`); return; }
    }
    input.value = ""; input.style.height = "auto"; showWelcome(false);
    makeMessage("user", text, false);
    const {article, contentBox} = makeMessage("assistant", "", false);
    const typing = document.createElement("span"); typing.className = "typing-dot"; contentBox.append(typing);
    state.controller = new AbortController(); setBusy(true);
    try {
      const response = await api(`/conversations/${state.conversationId}/messages/stream`, {method:"POST", body:requestBody(text), signal:state.controller.signal});
      typing.remove(); const finalText = await consumeStream(response, contentBox, state.controller.signal);
      addAssistantActions(article, contentBox, finalText);
      await refreshConversations();
    } catch (error) {
      typing.remove();
      if (error.name === "AbortError") { if (!contentBox.textContent) contentBox.textContent = "Generation stopped."; }
      else { contentBox.textContent = `Could not generate a response: ${error.message}`; toast(error.message); }
    } finally { state.controller = null; setBusy(false); refreshModelStatus(); }
  }
  function addAssistantActions(article, contentBox, text) {
    const body = article.querySelector(".message-body");
    body.querySelector(".message-actions")?.remove(); const actions = document.createElement("div"); actions.className = "message-actions";
    const copy = document.createElement("button"); copy.type = "button"; copy.textContent = "Copy"; copy.addEventListener("click", async () => { try { await navigator.clipboard.writeText(text); toast("Response copied"); } catch (_) { toast("Clipboard access is unavailable"); } });
    const regen = document.createElement("button"); regen.type = "button"; regen.textContent = "Regenerate"; regen.addEventListener("click", () => regenerate(article));
    actions.append(copy, regen); body.append(actions);
  }
  async function regenerate(article) {
    if (state.busy || !state.conversationId) return;
    article.remove(); const {article:nextArticle, contentBox} = makeMessage("assistant", "", false);
    const typing = document.createElement("span"); typing.className = "typing-dot"; contentBox.append(typing);
    state.controller = new AbortController(); setBusy(true);
    try {
      const response = await api(`/conversations/${state.conversationId}/regenerate/stream`, {method:"POST", signal:state.controller.signal});
      typing.remove(); const text = await consumeStream(response, contentBox, state.controller.signal); addAssistantActions(nextArticle, contentBox, text); await refreshConversations();
    } catch (error) { typing.remove(); contentBox.textContent = error.message; toast(error.message); }
    finally { state.controller = null; setBusy(false); }
  }
  async function refreshModelStatus() {
    try {
      const response = await api("/model/info"); state.model = await response.json();
      const available = Boolean(state.model.available);
      $("#sidebar-dot").className = `status-dot ${available ? "ready" : "down"}`;
      $("#sidebar-status").textContent = available ? `Checkpoint loaded · ${state.model.device}` : "No checkpoint loaded";
      $("#top-model-status").textContent = available ? `Local checkpoint · ${state.model.device}` : "Checkpoint unavailable";
      $("#unavailable-banner").classList.toggle("hidden", available);
      input.disabled = false;
    } catch (_) {
      $("#sidebar-dot").className = "status-dot down"; $("#sidebar-status").textContent = "Backend unavailable";
      $("#top-model-status").textContent = "Backend unavailable"; $("#unavailable-banner").classList.remove("hidden");
    }
  }
  function showModelInfo() {
    const info = state.model || {};
    const entries = [["Status",info.available ? "Checkpoint loaded" : "Unavailable"],["Device",info.device || "Not connected"],["Parameters",info.parameters?.toLocaleString?.() || "—"],["Training step",info.training_step ?? "—"],["Tokens seen",info.tokens_seen?.toLocaleString?.() || "—"],["Held-out quality",info.quality_validated ? "Validated" : "Not validated"],["Checkpoint",info.checkpoint || "Not configured"]];
    const content = $("#model-info-content"); content.replaceChildren();
    for (const [label,value] of entries) { const item=document.createElement("div");item.className="info-item";const name=document.createElement("span");name.textContent=label;const val=document.createElement("strong");val.textContent=String(value);item.append(name,val);content.append(item); }
    showModal("info-modal");
  }
  async function openEvaluation() {
    showModal("evaluation-modal"); const content = $("#evaluation-content"); content.innerHTML = '<div class="empty-evaluation">Loading recorded evaluation results…</div>';
    try {
      const response = await api("/evaluation/results"); const payload = await response.json(); content.replaceChildren();
      if (!payload.available || !payload.results) { const empty=document.createElement("div");empty.className="empty-evaluation";empty.textContent=payload.message || "No measured evaluation results are available yet.";content.append(empty);return; }
      const results = payload.results; const grid=document.createElement("div");grid.className="metric-grid";
      for (const [key,value] of Object.entries(results.metrics || results)) {
        if (value && typeof value === "object") continue;
        const card=document.createElement("div");card.className="metric-card";const label=document.createElement("span");label.textContent=key.replaceAll("_"," ");const metric=document.createElement("strong");metric.textContent=typeof value === "number" ? value.toLocaleString() : String(value);card.append(label,metric);grid.append(card);
      }
      content.append(grid);
      if (results.categories) { const categories=document.createElement("pre");categories.className="evaluation-json";categories.textContent=JSON.stringify(results.categories,null,2);content.append(categories); }
    } catch (error) { content.innerHTML = ""; const empty=document.createElement("div");empty.className="empty-evaluation";empty.textContent=`Evaluation results unavailable: ${error.message}`;content.append(empty); }
  }
  async function openSettings() {
    $("#api-url").value = state.apiUrl; $("#api-key").value = state.apiKey;
    $("#temperature").value = state.settings.temperature; $("#top-p").value = state.settings.top_p;
    $("#temperature-value").value = state.settings.temperature; $("#top-p-value").value = state.settings.top_p;
    $("#top-k").value = state.settings.top_k; $("#repetition-penalty").value = state.settings.repetition_penalty;
    $("#max-new-tokens").value = state.settings.max_new_tokens; showModal("settings-modal");
    try {
      const response=await api("/settings"); state.settings={...state.settings,...await response.json()};
      $("#temperature").value=state.settings.temperature; $("#top-p").value=state.settings.top_p;
      $("#temperature-value").value=state.settings.temperature; $("#top-p-value").value=state.settings.top_p;
      $("#top-k").value=state.settings.top_k; $("#repetition-penalty").value=state.settings.repetition_penalty;
      $("#max-new-tokens").value=state.settings.max_new_tokens;
    }
    catch (_) { $("#settings-note").textContent = "Backend settings will sync when it is available."; }
  }
  async function saveSettings() {
    state.apiUrl = $("#api-url").value.trim().replace(/\/$/, "") || location.origin;
    state.apiKey = $("#api-key").value; localStorage.setItem("shift1.apiUrl",state.apiUrl); localStorage.setItem("shift1.apiKey",state.apiKey);
    state.settings = {temperature:Number($("#temperature").value),top_p:Number($("#top-p").value),top_k:Number($("#top-k").value),repetition_penalty:Number($("#repetition-penalty").value),max_new_tokens:Number($("#max-new-tokens").value),stop_sequences:state.settings.stop_sequences || []};
    try { const response=await api("/settings",{method:"PATCH",body:JSON.stringify(state.settings)});state.settings={...state.settings,...await response.json()};$("#settings-note").textContent="Saved to the local backend and this browser."; }
    catch (error) { $("#settings-note").textContent=`Saved in this browser. Backend sync: ${error.message}`; }
    hideModal("settings-modal"); await refreshModelStatus();
  }
  async function loadSavedSettings() {
    try { const response=await api("/settings");state.settings={...state.settings,...await response.json()}; }
    catch (_) {}
  }
  async function loadConfiguredModel() {
    try { await api("/model/load",{method:"POST",body:JSON.stringify({})}); toast("Configured checkpoint loaded"); }
    catch (error) { toast(error.message); }
    await refreshModelStatus(); showModelInfo();
  }

  $("#composer-form").addEventListener("submit", event => { event.preventDefault(); sendMessage(); });
  input.addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(); } });
  input.addEventListener("input", () => { input.style.height="auto"; input.style.height=`${Math.min(input.scrollHeight,180)}px`; });
  $("#stop-generation").addEventListener("click", () => state.controller?.abort());
  $("#new-chat").addEventListener("click", newConversation);
  $("#settings-open").addEventListener("click", openSettings); $("#top-settings").addEventListener("click", openSettings);
  $("#settings-save").addEventListener("click", saveSettings);
  $("#model-info-open").addEventListener("click", showModelInfo); $("#load-model").addEventListener("click", loadConfiguredModel);
  $("#evaluation-open").addEventListener("click", openEvaluation);
  $("#open-sidebar").addEventListener("click", () => $("#sidebar").classList.add("open")); $("#close-sidebar").addEventListener("click", () => $("#sidebar").classList.remove("open"));
  document.querySelectorAll("[data-close]").forEach(button => button.addEventListener("click", () => hideModal(button.dataset.close)));
  document.querySelectorAll(".modal-backdrop").forEach(backdrop => backdrop.addEventListener("click", event => { if (event.target===backdrop) backdrop.classList.add("hidden"); }));
  $("#temperature").addEventListener("input",event=>$("#temperature-value").value=event.target.value);
  $("#top-p").addEventListener("input",event=>$("#top-p-value").value=event.target.value);
  document.querySelectorAll(".suggestions button").forEach(button=>button.addEventListener("click",()=>{input.value=button.dataset.prompt;input.focus();input.setSelectionRange(input.value.length,input.value.length);input.dispatchEvent(new Event("input"));}));
  document.addEventListener("keydown",event=>{if(event.key==="Escape")document.querySelectorAll(".modal-backdrop").forEach(item=>item.classList.add("hidden"));});
  (async()=>{await loadSavedSettings();await refreshModelStatus();await refreshConversations();const initial=state.conversations[0];if(initial)await selectConversation(initial.id);else showWelcome(true);})();
})();
