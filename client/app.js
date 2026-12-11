(() => {
  "use strict";
  const DEFAULT_SERVER = "http://<PROBOOK-HOTSPOT-IP>:8000";
  const SERVER_KEY = "sahaaya.server";
  const SESSION_KEY = "sahaaya.session";
  const SAVE_KEY = "sahaaya.save";
  const LOCALHOST_SERVER_RE = /^https?:\/\/localhost:8000$/i;
  const $ = (id) => document.getElementById(id);
  const messages = $("messages");
  const input = $("messageInput");
  const typing = $("typing");
  const form = $("chatForm");
  const saveToggle = $("saveToggle");
  const storedServer = (localStorage.getItem(SERVER_KEY) || "").trim().replace(/\/+$/, "");
  if (LOCALHOST_SERVER_RE.test(storedServer)) {
    localStorage.removeItem(SERVER_KEY);
  }
  let server = !storedServer || LOCALHOST_SERVER_RE.test(storedServer) ? DEFAULT_SERVER : storedServer;
  let session = localStorage.getItem(SESSION_KEY) || crypto.randomUUID();
  localStorage.setItem(SESSION_KEY, session);
  let saveHistory = localStorage.getItem(SAVE_KEY) === "true";
  let recorder = null;
  let recordingTimer = null;
  let chunks = [];
  let busy = false;
  let toastTimer;
  saveToggle.setAttribute("aria-pressed", String(saveHistory));

  function showToast(text) {
    const toast = $("toast");
    toast.textContent = text;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 3200);
  }
  function setBusy(value) {
    busy = value;
    $("sendBtn").disabled = value;
    typing.hidden = !value;
    if (value) messages.scrollTop = messages.scrollHeight;
  }
  function addMessage(role, text, time = "just now") {
    const row = document.createElement("div");
    row.className = `message-row ${role === "user" ? "user-row" : "assistant-row"}`;
    if (role === "assistant") {
      const avatar = document.createElement("div");
      avatar.className = "message-avatar";
      avatar.textContent = "✳";
      row.append(avatar);
    }
    const content = document.createElement("div");
    content.className = "message-content";
    const meta = document.createElement("div");
    meta.className = "message-meta";
    const who = document.createTextNode(role === "user" ? "You" : "Sahaaya");
    const stamp = document.createElement("span");
    stamp.textContent = time;
    meta.append(who, stamp);
    const bubble = document.createElement("div");
    bubble.className = `bubble ${role === "user" ? "user-bubble" : "assistant-bubble"}`;
    bubble.textContent = text;
    content.append(meta, bubble);
    row.append(content);
    $("suggestions")?.remove();
    messages.append(row);
    messages.scrollTop = messages.scrollHeight;
    return row;
  }
  function isConfiguredServer(url) {
    if (!url || /[<>]/.test(url)) return false;
    try {
      const parsed = new URL(url);
      return /^https?:$/.test(parsed.protocol);
    } catch {
      return false;
    }
  }
  function setConnectionStatus(state, label) {
    const statusEl = document.querySelector(".local-status");
    const dotEl = document.querySelector(".online-dot");
    if (statusEl) {
      statusEl.dataset.state = state;
      const textNode = Array.from(statusEl.childNodes).find((node) => node.nodeType === Node.TEXT_NODE);
      if (textNode) textNode.textContent = ` ${label}`;
    }
    if (dotEl) dotEl.dataset.state = state;
  }
  async function checkHealth({ notifyOnError = false } = {}) {
    if (!isConfiguredServer(server)) {
      setConnectionStatus("offline", "Server not set");
      return false;
    }
    setConnectionStatus("checking", "Connecting…");
    const base = server.replace(/\/+$/, "");
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 5000);
    try {
      // Server exposes /api/health; fall back to /health for reverse proxies.
      let response = await fetch(`${base}/api/health`, { method: "GET", signal: controller.signal });
      if (response.status === 404) {
        response = await fetch(`${base}/health`, { method: "GET", signal: controller.signal });
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      setConnectionStatus("online", "Connected");
      return true;
    } catch {
      setConnectionStatus("offline", "Server offline");
      if (notifyOnError) {
        showToast("Saved address, but couldn’t reach the Sahaaya server yet.");
      }
      return false;
    } finally {
      clearTimeout(timeoutId);
    }
  }
  async function request(path, options = {}) {
    let response;
    try {
      response = await fetch(`${server.replace(/\/+$/, "")}${path}`, { ...options, headers: { ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }), ...(options.headers || {}) } });
    } catch {
      throw new Error("Couldn’t reach your Sahaaya server. Check the server address and that both devices are on the same Wi-Fi.");
    }
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || `The server returned an error (${response.status}).`);
    return payload;
  }
  async function sendMessage(text) {
    const clean = text.trim();
    if (!isConfiguredServer(server)) {
      $("serverUrl").value = "";
      $("settingsDialog").showModal();
      showToast("Connect to your Sahaaya server to begin.");
      return;
    }
    if (!clean || busy) return;
    addMessage("user", clean);
    input.value = "";
    input.style.height = "auto";
    setBusy(true);
    try {
      const result = await request("/api/chat", { method: "POST", body: JSON.stringify({ session_id: session, message: clean, save_history: saveHistory }) });
      addMessage("assistant", result.reply);
    } catch (error) {
      addMessage("assistant", error.message);
    } finally {
      setBusy(false);
      input.focus();
    }
  }
  form.addEventListener("submit", (event) => { event.preventDefault(); sendMessage(input.value); });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 130)}px`; });
  document.querySelectorAll(".suggestion").forEach((button) => button.addEventListener("click", () => sendMessage(button.textContent)));
  saveToggle.addEventListener("click", () => {
    saveHistory = !saveHistory;
    localStorage.setItem(SAVE_KEY, String(saveHistory));
    saveToggle.setAttribute("aria-pressed", String(saveHistory));
    showToast(saveHistory ? "Conversation saving is on for this session." : "Conversation saving is off.");
  });
  $("newChatBtn").addEventListener("click", async () => {
    if (saveHistory) {
      try { await request(`/api/history/${session}`, { method: "DELETE" }); } catch { /* The local reset still succeeds. */ }
    }
    session = crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, session);
    messages.replaceChildren();
    const row = addMessage("assistant", "A fresh start. I’m here with you. What would you like to talk about?");
    row.querySelector(".message-meta span").textContent = "just now";
    showToast("Started a new conversation.");
  });
  $("settingsBtn").addEventListener("click", () => {
    $("serverUrl").value = isConfiguredServer(server) ? server : "";
    $("settingsDialog").showModal();
  });
  $("closeSettingsBtn").addEventListener("click", () => $("settingsDialog").close());
  $("cancelSettingsBtn").addEventListener("click", () => $("settingsDialog").close());
  $("settingsForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const value = $("serverUrl").value.trim().replace(/\/+$/, "");
    if (!value) { showToast("Enter your server’s local Wi-Fi address."); return; }
    if (!isConfiguredServer(value)) {
      showToast("Use a complete address such as http://192.168.137.10:8000.");
      return;
    }
    server = value;
    localStorage.setItem(SERVER_KEY, server);
    $("settingsDialog").close();
    showToast("Server address saved.");
    await checkHealth({ notifyOnError: true });
  });
  $("privacyInfo").addEventListener("click", () => showToast("Messages are not saved unless you switch on conversation saving."));
  $("helpBtn").addEventListener("click", () => $("infoDialog").showModal());

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      showToast("Voice recording needs a supported browser and a secure connection (HTTPS or localhost).");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/ogg"].find((item) => MediaRecorder.isTypeSupported(item));
      recorder = type ? new MediaRecorder(stream, { mimeType: type }) : new MediaRecorder(stream);
      chunks = [];
      recorder.addEventListener("dataavailable", (event) => { if (event.data.size) chunks.push(event.data); });
      recorder.addEventListener("stop", async () => {
        stream.getTracks().forEach((track) => track.stop());
        clearTimeout(recordingTimer);
        $("micBtn").classList.remove("recording");
        $("micBtn").setAttribute("aria-label", "Record a voice message");
        if (!chunks.length) return;
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (blob.size > 12 * 1024 * 1024) { showToast("That recording is too large. Please try a shorter message."); return; }
        await sendAudio(blob);
      });
      recorder.start();
      clearTimeout(recordingTimer);
      recordingTimer = setTimeout(() => { if (recorder?.state === "recording") { recorder.stop(); showToast("Recording stopped at two minutes."); } }, 120000);
      $("micBtn").classList.add("recording");
      $("micBtn").setAttribute("aria-label", "Stop recording and send");
      showToast("Recording. Select the microphone again when you’re ready to send.");
    } catch {
      showToast("Microphone access wasn’t available. Check your browser permission and try again.");
    }
  }
  async function sendAudio(blob) {
    if (busy) return;
    addMessage("user", "🎙 Voice message");
    setBusy(true);
    const data = new FormData();
    data.append("session_id", session);
    data.append("save_history", String(saveHistory));
    data.append("audio", blob, blob.type.includes("ogg") ? "recording.ogg" : "recording.webm");
    try {
      const result = await request("/api/voice", { method: "POST", body: data });
      const last = messages.querySelector(".user-row:last-of-type .user-bubble");
      if (last) last.textContent = `“${result.transcript}”`;
      addMessage("assistant", result.reply);
    } catch (error) {
      addMessage("assistant", error.message);
    } finally { setBusy(false); }
  }
  if (!isConfiguredServer(server)) {
    setConnectionStatus("offline", "Server not set");
    setTimeout(() => {
      $("serverUrl").value = "";
      $("settingsDialog").showModal();
    }, 300);
  } else {
    checkHealth();
  }

  $("micBtn").addEventListener("click", () => {
    if (recorder?.state === "recording") recorder.stop();
    else if (!busy) startRecording();
  });
})();
