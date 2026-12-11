(() => {
  "use strict";
  const DEFAULT_SERVER = "http://192.168.137.195:8000";
  const SERVER_KEY = "sahaaya.server";
  const SESSION_KEY = "sahaaya.session";
  const SAVE_KEY = "sahaaya.save";
  const LANG_KEY = "sahaaya.lang";
  const AUTOSPEAK_KEY = "sahaaya.autospeak";
  const LOCALHOST_SERVER_RE = /^https?:\/\/localhost:8000$/i;
  const MALAYALAM_RE = /[\u0D00-\u0D7F]/;

  const $ = (id) => document.getElementById(id);
  const messages = $("messages");
  const input = $("messageInput");
  const typing = $("typing");
  const typingLabel = $("typingLabel");
  const form = $("chatForm");
  const saveToggle = $("saveToggle");
  const autoSpeakBtn = $("autoSpeakBtn");
  const liveVoiceBtn = $("liveVoiceBtn");
  const liveVoiceLabel = $("liveVoiceLabel");
  const voiceOrbCard = $("voiceOrbCard");
  const voiceStateBadge = $("voiceStateBadge");
  const chatVoiceBadge = $("chatVoiceBadge");
  const wavePrimary = $("wavePrimary");
  const waveSecondary = $("waveSecondary");
  const orbRingOuter = $("orbRingOuter");
  const orbRingInner = $("orbRingInner");
  const orbCore = $("orbCore");
  const orbCoreHalo = $("orbCoreHalo");
  const orbGlow = $("orbGlow");

  const storedServer = (localStorage.getItem(SERVER_KEY) || "").trim().replace(/\/+$/, "");
  if (LOCALHOST_SERVER_RE.test(storedServer)) {
    localStorage.removeItem(SERVER_KEY);
  }
  let server = !storedServer || LOCALHOST_SERVER_RE.test(storedServer) ? DEFAULT_SERVER : storedServer;
  let session = localStorage.getItem(SESSION_KEY) || crypto.randomUUID();
  localStorage.setItem(SESSION_KEY, session);
  let saveHistory = localStorage.getItem(SAVE_KEY) === "true";
  let currentLang = localStorage.getItem(LANG_KEY) === "ml" ? "ml" : "en";
  let autoSpeak = localStorage.getItem(AUTOSPEAK_KEY) !== "false";

  let recorder = null;
  let recordingTimer = null;
  let pttStream = null;
  let pttSource = null;
  let pttAnalyser = null;
  let chunks = [];
  let busy = false;
  let toastTimer;

  let audioCtx = null;
  let activeAudioSource = null;
  let activeFallbackAudio = null;
  let activeSpeakButton = null;
  let activePlaybackDone = null;
  let playbackAnalyser = null;
  let activeAnalyser = null;
  let orbRafId = null;
  let voiceState = "idle";

  let liveCallActive = false;
  let liveCallGen = 0;
  let liveStream = null;
  let liveSource = null;
  let liveAnalyser = null;
  let liveRecorder = null;
  let liveFetchAbort = null;

  saveToggle.setAttribute("aria-pressed", String(saveHistory));
  autoSpeakBtn.setAttribute("aria-pressed", String(autoSpeak));

  const REST_WAVE_PRIMARY = "M74 151c22-1 19-20 37-20s12 39 29 39 13-83 30-83 11 119 28 119 13-74 29-74 12 35 30 35 10-14 29-16";
  const REST_WAVE_SECONDARY = "M90 188c20 0 20 10 39 10s16-28 34-28 14 42 32 42 15-35 34-35 14 14 39 14";

  function showToast(text) {
    const toast = $("toast");
    toast.textContent = text;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 3400);
  }

  function applyLanguageUI() {
    document.querySelectorAll(".lang-pill").forEach((pill) => {
      pill.classList.toggle("active", pill.dataset.lang === currentLang);
    });
    input.placeholder = currentLang === "ml"
      ? "മനസ്സിലുള്ളത് മലയാളത്തിലോ ഇംഗ്ലീഷിലോ പങ്കുവെക്കാം…"
      : "Share what’s on your mind…";
  }

  function setVoiceState(state, label) {
    voiceState = state;
    const defaultLabels = {
      idle: "Here with you, at your pace",
      listening: "Listening…",
      thinking: "Thinking…",
      speaking: "Speaking…",
    };
    const pillLabels = {
      idle: "Ready",
      listening: "Listening…",
      thinking: "Thinking…",
      speaking: "Speaking…",
    };
    if (voiceOrbCard) voiceOrbCard.dataset.voiceState = state;
    if (voiceStateBadge) voiceStateBadge.textContent = label || defaultLabels[state] || defaultLabels.idle;
    if (chatVoiceBadge) {
      chatVoiceBadge.dataset.voiceState = state;
      chatVoiceBadge.textContent = pillLabels[state] || "Ready";
    }
    if (state === "idle" && !activeAnalyser) {
      stopOrbLoop();
      resetOrbGeometry();
    } else {
      startOrbLoop();
    }
  }

  function setBusy(value, label = "Sahaaya is thinking") {
    busy = value;
    $("sendBtn").disabled = value;
    typing.hidden = !value;
    if (typingLabel) typingLabel.textContent = label;
    if (value) messages.scrollTop = messages.scrollHeight;
  }

  function getAudioContext() {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    if (!audioCtx) audioCtx = new Ctx();
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
    return audioCtx;
  }

  function buildWavePath(xStart, xEnd, baseY, amp, phase, freqData) {
    const points = 24;
    const step = (xEnd - xStart) / points;
    let d = "";
    for (let i = 0; i <= points; i += 1) {
      const progress = i / points;
      const envelope = Math.sin(progress * Math.PI);
      const bin = freqData ? freqData[Math.min(freqData.length - 1, Math.floor(progress * 28))] / 255 : 0.4;
      const offset = Math.sin(progress * Math.PI * 5 + phase) * amp * (0.45 + bin * 1.15) * envelope;
      const x = (xStart + i * step).toFixed(1);
      const y = (baseY + offset).toFixed(1);
      d += i === 0 ? `M${x} ${y}` : ` L${x} ${y}`;
    }
    return d;
  }

  function resetOrbGeometry() {
    if (wavePrimary) wavePrimary.setAttribute("d", REST_WAVE_PRIMARY);
    if (waveSecondary) waveSecondary.setAttribute("d", REST_WAVE_SECONDARY);
    if (orbRingOuter) orbRingOuter.setAttribute("r", "85");
    if (orbRingInner) orbRingInner.setAttribute("r", "109");
    if (orbCore) orbCore.setAttribute("r", "5");
    if (orbCoreHalo) orbCoreHalo.setAttribute("r", "14");
    if (orbGlow) orbGlow.style.transform = "scale(1)";
  }

  function measureRms(analyser) {
    if (!analyser) return { rms: 0, freq: null };
    const timeData = new Uint8Array(analyser.fftSize);
    analyser.getByteTimeDomainData(timeData);
    let sum = 0;
    for (let i = 0; i < timeData.length; i += 1) {
      const centered = (timeData[i] - 128) / 128;
      sum += centered * centered;
    }
    const freq = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(freq);
    return { rms: Math.sqrt(sum / timeData.length), freq };
  }

  function startOrbLoop() {
    if (orbRafId !== null) return;
    const render = (now) => {
      if (voiceState === "idle" && !activeAnalyser) {
        orbRafId = null;
        resetOrbGeometry();
        return;
      }
      const t = now * 0.004;
      let energy = 0;
      let freq = null;
      if (activeAnalyser && (voiceState === "listening" || voiceState === "speaking")) {
        const sample = measureRms(activeAnalyser);
        energy = Math.min(1, sample.rms * 6.5);
        freq = sample.freq;
      } else if (voiceState === "thinking") {
        energy = 0.25 + 0.14 * Math.sin(t * 0.9);
      } else if (voiceState === "speaking" || voiceState === "listening") {
        energy = 0.35 + 0.2 * Math.sin(t * 1.4);
      }

      const primaryAmp = 10 + energy * 46;
      const secondaryAmp = 6 + energy * 24;
      if (wavePrimary) wavePrimary.setAttribute("d", buildWavePath(74, 286, 151, primaryAmp, t, freq));
      if (waveSecondary) waveSecondary.setAttribute("d", buildWavePath(90, 268, 184, secondaryAmp, -t * 0.8, freq));
      if (orbRingOuter) orbRingOuter.setAttribute("r", (85 + energy * 14).toFixed(1));
      if (orbRingInner) orbRingInner.setAttribute("r", (109 + energy * 18).toFixed(1));
      if (orbCore) orbCore.setAttribute("r", (5 + energy * 3.5).toFixed(1));
      if (orbCoreHalo) orbCoreHalo.setAttribute("r", (14 + energy * 18).toFixed(1));
      if (orbGlow) orbGlow.style.transform = `scale(${(1 + energy * 0.38).toFixed(2)})`;
      orbRafId = requestAnimationFrame(render);
    };
    orbRafId = requestAnimationFrame(render);
  }

  function stopOrbLoop() {
    if (orbRafId !== null) {
      cancelAnimationFrame(orbRafId);
      orbRafId = null;
    }
  }

  function createSpeakButton(textGetter, langHint = "auto", cachedAudio = "") {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "speak-btn";
    btn.setAttribute("aria-label", "Speak message");
    btn.title = "Play spoken reply";
    btn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M11 5 6 9H2v6h4l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/></svg>';
    if (cachedAudio) btn.dataset.audioBase64 = cachedAudio;
    btn.addEventListener("click", () => {
      const content = typeof textGetter === "function" ? textGetter() : textGetter;
      speakMessage(content, langHint, btn);
    });
    return btn;
  }

  function wireExistingSpeakButtons() {
    messages.querySelectorAll(".assistant-row").forEach((row) => {
      const btn = row.querySelector(".speak-btn");
      const bubble = row.querySelector(".assistant-bubble");
      if (btn && bubble && !btn.dataset.wired) {
        btn.dataset.wired = "1";
        btn.addEventListener("click", () => speakMessage(bubble.textContent || "", "auto", btn));
      }
    });
  }

  function addMessage(role, text, { time = "just now", audioBase64 = "", lang = "auto" } = {}) {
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

    let speakBtn = null;
    if (role === "assistant") {
      speakBtn = createSpeakButton(() => bubble.textContent || "", lang, audioBase64);
      speakBtn.dataset.wired = "1";
      meta.append(speakBtn);
    }

    const bubble = document.createElement("div");
    bubble.className = `bubble ${role === "user" ? "user-bubble" : "assistant-bubble"}`;
    bubble.textContent = text;
    content.append(meta, bubble);
    row.append(content);
    $("suggestions")?.remove();
    messages.append(row);
    messages.scrollTop = messages.scrollHeight;
    return { row, bubble, speakBtn };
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
      response = await fetch(`${server.replace(/\/+$/, "")}${path}`, {
        ...options,
        headers: {
          ...(options.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
          ...(options.headers || {}),
        },
      });
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      throw new Error("Couldn’t reach your Sahaaya server. Check the server address and that both devices are on the same Wi-Fi.");
    }
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const err = new Error(payload.detail || `The server returned an error (${response.status}).`);
      err.status = response.status;
      throw err;
    }
    return payload;
  }

  function stopPlayback() {
    if (activeAudioSource) {
      try { activeAudioSource.onended = null; activeAudioSource.stop(); } catch {}
      try { activeAudioSource.disconnect(); } catch {}
      activeAudioSource = null;
    }
    if (activeFallbackAudio) {
      try { activeFallbackAudio.pause(); activeFallbackAudio.currentTime = 0; } catch {}
      activeFallbackAudio = null;
    }
    if (activeSpeakButton) {
      activeSpeakButton.classList.remove("playing");
      activeSpeakButton.setAttribute("aria-label", "Speak message");
      activeSpeakButton = null;
    }
    if (voiceState === "speaking") {
      activeAnalyser = liveCallActive ? liveAnalyser : null;
      setVoiceState(liveCallActive ? "listening" : "idle");
    }
    if (activePlaybackDone) {
      const done = activePlaybackDone;
      activePlaybackDone = null;
      done();
    }
  }

  function base64ToArrayBuffer(b64) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes.buffer;
  }

  async function playBase64Wav(base64Audio, buttonEl = null) {
    if (!base64Audio) return;
    stopPlayback();

    const finish = () => {
      if (buttonEl) {
        buttonEl.classList.remove("playing");
        buttonEl.setAttribute("aria-label", "Speak message");
      }
      activeAudioSource = null;
      activeFallbackAudio = null;
      activeSpeakButton = null;
      activeAnalyser = liveCallActive ? liveAnalyser : null;
      if (voiceState === "speaking") {
        setVoiceState(liveCallActive ? "listening" : "idle");
      }
      if (activePlaybackDone) {
        const resolve = activePlaybackDone;
        activePlaybackDone = null;
        resolve();
      }
    };

    if (buttonEl) {
      buttonEl.classList.add("playing");
      buttonEl.setAttribute("aria-label", "Stop speaking");
      activeSpeakButton = buttonEl;
    }

    const ctx = getAudioContext();
    if (ctx) {
      try {
        const buffer = await ctx.decodeAudioData(base64ToArrayBuffer(base64Audio));
        return await new Promise((resolve) => {
          activePlaybackDone = resolve;
          const source = ctx.createBufferSource();
          source.buffer = buffer;
          if (!playbackAnalyser) {
            playbackAnalyser = ctx.createAnalyser();
            playbackAnalyser.fftSize = 256;
          }
          source.connect(playbackAnalyser);
          playbackAnalyser.connect(ctx.destination);
          activeAudioSource = source;
          activeAnalyser = playbackAnalyser;
          setVoiceState("speaking");
          source.onended = finish;
          source.start(0);
        });
      } catch {
        // Fall through to HTMLAudioElement fallback.
      }
    }

    return new Promise((resolve) => {
      activePlaybackDone = resolve;
      const audio = new Audio(`data:audio/wav;base64,${base64Audio}`);
      activeFallbackAudio = audio;
      activeAnalyser = null;
      setVoiceState("speaking");
      audio.addEventListener("ended", finish, { once: true });
      audio.addEventListener("error", finish, { once: true });
      audio.play().catch(finish);
    });
  }

  async function speakMessage(text, langHint, buttonEl) {
    const clean = (text || "").trim();
    if (!clean) return;
    if (buttonEl && buttonEl === activeSpeakButton) {
      stopPlayback();
      return;
    }
    if (!isConfiguredServer(server)) {
      $("settingsDialog").showModal();
      return;
    }
    const cached = buttonEl?.dataset.audioBase64;
    if (cached) {
      await playBase64Wav(cached, buttonEl);
      return;
    }
    const targetLang = MALAYALAM_RE.test(clean) ? "ml" : (langHint !== "auto" ? langHint : currentLang);
    if (buttonEl) buttonEl.classList.add("loading");
    try {
      const result = await request("/tts", {
        method: "POST",
        body: JSON.stringify({ text: clean, lang: targetLang }),
      });
      if (result.audio_base64) {
        if (buttonEl) buttonEl.dataset.audioBase64 = result.audio_base64;
        await playBase64Wav(result.audio_base64, buttonEl);
      }
    } catch (error) {
      showToast(error.message || "Voice synthesis is unavailable right now.");
    } finally {
      if (buttonEl) buttonEl.classList.remove("loading");
    }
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
    stopPlayback();
    addMessage("user", clean);
    input.value = "";
    input.style.height = "auto";
    setBusy(true, "Sahaaya is thinking");
    setVoiceState("thinking");
    try {
      const result = await request("/chat", {
        method: "POST",
        body: JSON.stringify({
          session_id: session,
          message: clean,
          lang: MALAYALAM_RE.test(clean) ? "ml" : currentLang,
          speak: autoSpeak,
          save_history: saveHistory,
        }),
      });
      const { speakBtn } = addMessage("assistant", result.reply, {
        audioBase64: result.audio_base64 || "",
        lang: result.lang || currentLang,
      });
      setBusy(false);
      if (autoSpeak && result.audio_base64) {
        await playBase64Wav(result.audio_base64, speakBtn);
      } else {
        setVoiceState(liveCallActive ? "listening" : "idle");
      }
    } catch (error) {
      addMessage("assistant", error.message);
      setBusy(false);
      setVoiceState("idle");
    } finally {
      input.focus();
    }
  }

  function cleanupPttAudio() {
    if (pttSource) {
      try { pttSource.disconnect(); } catch {}
      pttSource = null;
    }
    if (pttStream) {
      pttStream.getTracks().forEach((t) => t.stop());
      pttStream = null;
    }
    pttAnalyser = null;
    if (!liveCallActive && voiceState === "listening") {
      activeAnalyser = null;
      setVoiceState("idle");
    }
  }

  async function startPttRecording() {
    if (liveCallActive) {
      showToast("End Live Voice call first to use push-to-talk.");
      return;
    }
    if (!isConfiguredServer(server)) {
      $("settingsDialog").showModal();
      showToast("Connect to your Sahaaya server first.");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      showToast("Voice recording needs a supported browser and a secure connection (HTTPS or localhost).");
      return;
    }
    stopPlayback();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      pttStream = stream;
      const ctx = getAudioContext();
      if (ctx) {
        pttSource = ctx.createMediaStreamSource(stream);
        pttAnalyser = ctx.createAnalyser();
        pttAnalyser.fftSize = 512;
        pttSource.connect(pttAnalyser);
        activeAnalyser = pttAnalyser;
      }

      const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/ogg"].find((item) => MediaRecorder.isTypeSupported(item));
      recorder = type ? new MediaRecorder(stream, { mimeType: type }) : new MediaRecorder(stream);
      chunks = [];
      recorder.addEventListener("dataavailable", (event) => {
        if (event.data.size) chunks.push(event.data);
      });
      recorder.addEventListener("stop", async () => {
        clearTimeout(recordingTimer);
        $("micBtn").classList.remove("recording");
        $("micBtn").setAttribute("aria-label", "Record a voice message");
        cleanupPttAudio();
        if (!chunks.length) {
          setVoiceState("idle");
          return;
        }
        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (blob.size > 12 * 1024 * 1024) {
          showToast("That recording is too large. Please try a shorter message.");
          setVoiceState("idle");
          return;
        }
        await sendVoiceTurn(blob);
      });
      recorder.start();
      setVoiceState("listening");
      clearTimeout(recordingTimer);
      recordingTimer = setTimeout(() => {
        if (recorder?.state === "recording") {
          recorder.stop();
          showToast("Recording stopped at two minutes.");
        }
      }, 120000);
      $("micBtn").classList.add("recording");
      $("micBtn").setAttribute("aria-label", "Stop recording and send");
    } catch {
      cleanupPttAudio();
      showToast("Microphone access wasn’t available. Check your browser permission and try again.");
    }
  }

  async function sendVoiceTurn(blob, { signal, forceSpeak = autoSpeak } = {}) {
    if (busy) return null;
    const { bubble: userBubble } = addMessage("user", "🎙 Listening…");
    setBusy(true, "Transcribing & thinking");
    setVoiceState("thinking");

    const data = new FormData();
    data.append("session_id", session);
    data.append("lang", currentLang);
    data.append("save_history", String(saveHistory));
    data.append("file", blob, blob.type.includes("ogg") ? "recording.ogg" : "recording.webm");

    try {
      const result = await request("/talk", { method: "POST", body: data, signal });
      userBubble.textContent = result.transcript ? `“${result.transcript}”` : "🎙 Voice message";
      const { speakBtn } = addMessage("assistant", result.reply, {
        audioBase64: result.audio_base64 || "",
        lang: result.lang || currentLang,
      });
      setBusy(false);
      if (forceSpeak && result.audio_base64) {
        await playBase64Wav(result.audio_base64, speakBtn);
      } else {
        setVoiceState(liveCallActive ? "listening" : "idle");
      }
      return result;
    } catch (error) {
      setBusy(false);
      if (error?.name === "AbortError") {
        userBubble.closest(".message-row")?.remove();
        return null;
      }
      userBubble.textContent = "🎙 Voice message";
      addMessage("assistant", error.message);
      if (liveCallActive && (error?.status === 503 || !error?.status)) {
        stopLiveVoiceCall();
        showToast(error.message);
      } else {
        setVoiceState(liveCallActive ? "listening" : "idle");
      }
      return null;
    }
  }

  function recordUtteranceWithVad(gen) {
    return new Promise((resolve) => {
      if (!liveCallActive || gen !== liveCallGen || !liveStream || !liveAnalyser) {
        resolve(null);
        return;
      }

      const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/ogg"].find((item) => MediaRecorder.isTypeSupported(item));
      const rec = type ? new MediaRecorder(liveStream, { mimeType: type }) : new MediaRecorder(liveStream);
      liveRecorder = rec;
      const turnChunks = [];
      let hasSpoken = false;
      let speechStart = 0;
      let lastSpeechAt = 0;
      let consecutiveSpeechFrames = 0;
      let vadTimer = null;
      let settled = false;

      const SPEECH_THRESHOLD = 0.026;
      const SILENCE_THRESHOLD = 0.018;
      const SILENCE_MS = 1350;
      const MIN_SPEECH_MS = 350;
      const MAX_TURN_MS = 22000;

      const finish = (blob) => {
        if (settled) return;
        settled = true;
        clearInterval(vadTimer);
        if (liveRecorder === rec) liveRecorder = null;
        resolve(blob);
      };

      rec.addEventListener("dataavailable", (e) => {
        if (e.data.size) turnChunks.push(e.data);
      });
      rec.addEventListener("stop", () => {
        if (!liveCallActive || gen !== liveCallGen || !hasSpoken || !turnChunks.length) {
          finish(null);
          return;
        }
        finish(new Blob(turnChunks, { type: rec.mimeType || "audio/webm" }));
      });

      rec.start(250);
      activeAnalyser = liveAnalyser;
      setVoiceState("listening");

      vadTimer = setInterval(() => {
        if (!liveCallActive || gen !== liveCallGen) {
          if (rec.state === "recording") rec.stop();
          else finish(null);
          return;
        }
        const { rms } = measureRms(liveAnalyser);
        const now = performance.now();
        if (!hasSpoken) {
          if (rms > SPEECH_THRESHOLD) {
            consecutiveSpeechFrames += 1;
            if (consecutiveSpeechFrames >= 2) {
              hasSpoken = true;
              speechStart = now;
              lastSpeechAt = now;
            }
          } else {
            consecutiveSpeechFrames = 0;
          }
        } else {
          if (rms > SILENCE_THRESHOLD) {
            lastSpeechAt = now;
          }
          const spokeLongEnough = now - speechStart >= MIN_SPEECH_MS;
          const silentLongEnough = now - lastSpeechAt >= SILENCE_MS;
          const timedOut = now - speechStart >= MAX_TURN_MS;
          if ((spokeLongEnough && silentLongEnough) || timedOut) {
            if (rec.state === "recording") rec.stop();
          }
        }
      }, 60);
    });
  }

  async function startLiveVoiceCall() {
    if (!isConfiguredServer(server)) {
      $("settingsDialog").showModal();
      showToast("Connect to your Sahaaya server before starting Live Voice.");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      showToast("Live Voice needs microphone access over HTTPS or localhost.");
      return;
    }
    if (recorder?.state === "recording") {
      recorder.stop();
    }
    stopPlayback();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      liveStream = stream;
      const ctx = getAudioContext();
      if (!ctx) throw new Error("Web Audio API is unavailable.");
      liveSource = ctx.createMediaStreamSource(stream);
      liveAnalyser = ctx.createAnalyser();
      liveAnalyser.fftSize = 512;
      liveSource.connect(liveAnalyser);

      liveCallActive = true;
      liveCallGen += 1;
      const gen = liveCallGen;
      liveVoiceBtn.classList.add("active");
      liveVoiceBtn.setAttribute("aria-pressed", "true");
      liveVoiceLabel.textContent = "End Call";
      showToast("Live Voice started. Speak naturally — Sahaaya will listen and reply.");

      while (liveCallActive && gen === liveCallGen) {
        const blob = await recordUtteranceWithVad(gen);
        if (!liveCallActive || gen !== liveCallGen) break;
        if (!blob || blob.size < 1024) continue;

        liveFetchAbort = new AbortController();
        await sendVoiceTurn(blob, { signal: liveFetchAbort.signal, forceSpeak: true });
        liveFetchAbort = null;
      }
    } catch {
      stopLiveVoiceCall();
      showToast("Couldn’t start Live Voice. Check microphone permissions and try again.");
    }
  }

  function stopLiveVoiceCall() {
    liveCallActive = false;
    liveCallGen += 1;
    if (liveFetchAbort) {
      liveFetchAbort.abort();
      liveFetchAbort = null;
    }
    if (liveRecorder && liveRecorder.state === "recording") {
      try { liveRecorder.stop(); } catch {}
    }
    liveRecorder = null;
    if (liveSource) {
      try { liveSource.disconnect(); } catch {}
      liveSource = null;
    }
    if (liveStream) {
      liveStream.getTracks().forEach((t) => t.stop());
      liveStream = null;
    }
    liveAnalyser = null;
    activeAnalyser = null;
    stopPlayback();
    setBusy(false);
    setVoiceState("idle");
    liveVoiceBtn.classList.remove("active");
    liveVoiceBtn.setAttribute("aria-pressed", "false");
    liveVoiceLabel.textContent = "Live Voice";
  }

  // Event listeners
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(input.value);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  input.addEventListener("input", () => {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
  });

  document.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => sendMessage(button.textContent));
  });

  document.querySelectorAll(".lang-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      currentLang = pill.dataset.lang === "ml" ? "ml" : "en";
      localStorage.setItem(LANG_KEY, currentLang);
      applyLanguageUI();
      showToast(currentLang === "ml" ? "Language switched to Malayalam (മലയാളം)." : "Language switched to English.");
    });
  });

  autoSpeakBtn.addEventListener("click", () => {
    autoSpeak = !autoSpeak;
    localStorage.setItem(AUTOSPEAK_KEY, String(autoSpeak));
    autoSpeakBtn.setAttribute("aria-pressed", String(autoSpeak));
    if (!autoSpeak) stopPlayback();
    showToast(autoSpeak ? "Auto-Speak is on for replies." : "Auto-Speak is off.");
  });

  liveVoiceBtn.addEventListener("click", () => {
    if (liveCallActive) stopLiveVoiceCall();
    else startLiveVoiceCall();
  });

  $("micBtn").addEventListener("click", () => {
    if (recorder?.state === "recording") recorder.stop();
    else if (!busy) startPttRecording();
  });

  saveToggle.addEventListener("click", () => {
    saveHistory = !saveHistory;
    localStorage.setItem(SAVE_KEY, String(saveHistory));
    saveToggle.setAttribute("aria-pressed", String(saveHistory));
    showToast(saveHistory ? "Conversation saving is on for this session." : "Conversation saving is off.");
  });

  $("newChatBtn").addEventListener("click", async () => {
    stopPlayback();
    try { await request(`/history/${session}`, { method: "DELETE" }); } catch { /* Local reset still succeeds. */ }
    session = crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, session);
    messages.replaceChildren();
    const greeting = currentLang === "ml"
      ? "പുതിയൊരു തുടക്കം. ഞാൻ ഇവിടെയുണ്ട്. ഇന്ന് മനസ്സിൽ എന്താണ് ഉള്ളത്?"
      : "A fresh start. I’m here with you. What would you like to talk about?";
    addMessage("assistant", greeting, { lang: currentLang });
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
      showToast("Use a complete address such as http://192.168.137.195:8000.");
      return;
    }
    server = value;
    localStorage.setItem(SERVER_KEY, server);
    $("settingsDialog").close();
    showToast("Server address saved.");
    await checkHealth({ notifyOnError: true });
  });

  $("privacyInfo").addEventListener("click", () => showToast("Messages are not saved to disk unless you switch on conversation saving."));
  $("helpBtn").addEventListener("click", () => $("infoDialog").showModal());

  applyLanguageUI();
  wireExistingSpeakButtons();
  setVoiceState("idle");

  if (!isConfiguredServer(server)) {
    setConnectionStatus("offline", "Server not set");
    setTimeout(() => {
      $("serverUrl").value = "";
      $("settingsDialog").showModal();
    }, 300);
  } else {
    checkHealth();
  }
})();
