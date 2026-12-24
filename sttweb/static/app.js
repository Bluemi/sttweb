"use strict";

// Base path of the app; works when served from a sub-path behind a reverse
// proxy (e.g. https://example.com/stt/) as well as from the root.
const ROOT = location.pathname.replace(/[^/]*$/, "");

const $ = (id) => document.getElementById(id);
const player = $("player");
const transcriptEl = $("transcript");
const statusEl = $("status");
const recordBtn = $("record-btn");
const fileInput = $("file-input");
const transcribeBtn = $("transcribe-btn");
const editBtn = $("edit-btn");
const copyBtn = $("copy-btn");
const sourceInfo = $("source-info");
const recordTimer = $("record-timer");
const editHint = $("edit-hint");
const serverStatus = $("server-status");
const modelName = $("model-name");
const enforcedLang = $("enforced-lang");
const langBtn = $("lang-btn");

/* --------------------------------------------------------------------- i18n */

// With Parakeet the server auto-detects the spoken language; with Whisper the
// selected UI language (de/en) is sent with every request and enforced.
const LANG_KEY = "sttweb-lang";

function readSavedLang() {
  try { return localStorage.getItem(LANG_KEY); } catch { return null; }
}

let lang = readSavedLang() === "en" ? "en" : "de";   // German is the default

const I18N = {
  de: {
    page_title: "Sprache-zu-Text · sttweb",
    heading: "Sprache-zu-Text",
    audio_source: "1. Audioquelle",
    upload_file: "📂 Audiodatei hochladen",
    transcribe_again: "↻ Erneut transkribieren",
    transcript_heading: "2. Transkription",
    record_microphone: "Mikrofon aufnehmen",
    stop_recording: "Aufnahme beenden",
    copy_transcript: "📋 Transkription kopieren",
    edit: "Bearbeiten",
    done_editing: "Fertig bearbeiten",
    edit_hint: "Bearbeitungsmodus: Korrigieren Sie den Text bei Bedarf und klicken Sie dann auf „Fertig bearbeiten“. Die Wort-Zeitstempel beziehen sich weiterhin auf das Original-Audio.",
    footer_hint: "Ein Klick auf ein Wort springt zu dieser Stelle im Audio. Für das Mikrofon aufnehmen ist HTTPS (oder localhost) erforderlich.",
    model_ready: "Modell bereit ({device})",
    model_loading: "Modell wird noch geladen — die erste Transkription kann einen Moment dauern",
    server_unreachable: "Server nicht erreichbar",
    rec_https_required: "Für die Mikrofon-Aufnahme ist HTTPS (oder localhost) erforderlich. Bitte laden Sie stattdessen eine Audiodatei hoch.",
    mic_denied: "Zugriff auf das Mikrofon wurde verweigert: {msg}",
    recording_hint: "Aufnahme läuft… Klick auf „Aufnahme beenden“, wenn Sie fertig sind.",
    source_mic: "Mikrofon-Aufnahme",
    transcribing: "Transkribiere… bei langen Dateien kann das eine Weile dauern.",
    done_in: "Fertig in {seconds} s. Ein Klick auf ein Wort springt zu dieser Stelle im Audio.",
    done_no_speech: "Fertig, aber im Audio wurde keine Sprache erkannt.",
    transcribe_failed: "Transkription fehlgeschlagen: {detail}",
    empty_transcript: "(leere Transkription)",
    copied: "Transkription in die Zwischenablage kopiert.",
    copy_denied: "Kopieren nicht möglich — der Browser hat den Zugriff auf die Zwischenablage abgelehnt.",
    switch_lang: "Sprache wechseln",
    whisper_language: "Whisper erzwingt Sprache: {lang}",
  },
  en: {
    page_title: "Speech to Text · sttweb",
    heading: "Speech to Text",
    audio_source: "1. Audio source",
    upload_file: "📂 Upload audio file",
    transcribe_again: "↻ Transcribe again",
    transcript_heading: "2. Transcript",
    record_microphone: "Record microphone",
    stop_recording: "Stop recording",
    copy_transcript: "📋 Copy transcript",
    edit: "Edit",
    done_editing: "Done editing",
    edit_hint: "Edit mode: fix the text as needed, then click “Done editing”. Word timestamps keep referring to the original audio.",
    footer_hint: "Click any word to jump to that point in the audio. Recording the microphone requires HTTPS (or localhost).",
    model_ready: "model ready ({device})",
    model_loading: "model is still loading — the first transcription may take a moment",
    server_unreachable: "server unreachable",
    rec_https_required: "Microphone recording requires HTTPS (or localhost). Please upload an audio file instead.",
    mic_denied: "Microphone access was denied: {msg}",
    recording_hint: "Recording… click “Stop recording” when you are done.",
    source_mic: "Microphone recording",
    transcribing: "Transcribing… this can take a while for long files.",
    done_in: "Done in {seconds} s. Click any word to jump to that point in the audio.",
    done_no_speech: "Done, but no speech was detected in the audio.",
    transcribe_failed: "Transcription failed: {detail}",
    empty_transcript: "(empty transcript)",
    copied: "Transcript copied to the clipboard.",
    copy_denied: "Could not copy — clipboard access was denied by the browser.",
    switch_lang: "Switch language",
    whisper_language: "Whisper enforces language: {lang}",
  },
};

function t(key) {
  return (I18N[lang] && I18N[lang][key]) || I18N.en[key] || key;
}

function formatMsg(key, params) {
  let msg = t(key);
  if (params) {
    for (const [name, value] of Object.entries(params)) {
      msg = msg.replaceAll("{" + name + "}", value);
    }
  }
  return msg;
}

langBtn.addEventListener("click", () => {
  lang = lang === "de" ? "en" : "de";
  try { localStorage.setItem(LANG_KEY, lang); } catch { /* e.g. private mode */ }
  applyLang();
});

// Re-renders all UI text: static markup, dynamic status messages, button
// labels and async results that are already on screen. The transcript itself
// is user data (spoken language) and is never translated.
function applyLang() {
  document.documentElement.lang = lang;
  document.title = t("page_title");
  for (const el of document.querySelectorAll("[data-i18n]")) {
    el.textContent = t(el.dataset.i18n);
  }
  langBtn.textContent = lang === "de" ? "English" : "Deutsch";
  langBtn.title = t("switch_lang");
  langBtn.setAttribute("aria-label", t("switch_lang"));
  updateRecordBtnLabel();
  updateEditBtnLabel();
  if (lastStatus) setStatus(lastStatus.key, lastStatus.params, lastStatus.kind);
  if (transcriptRendered && !words.length) transcriptEl.textContent = t("empty_transcript");
  refreshSourceInfo();
  checkServer();
}

let audioBlob = null;
let objectUrl = null;
let words = [];        // [{word, start, end}, ...] sorted by start
let wordEls = [];      // matching <span> elements
let currentWordEl = null;
let editMode = false;
let transcriptRendered = false;   // renderTranscript() ran at least once

let mediaRecorder = null;
let recChunks = [];
let recTimerId = null;
let recSeconds = 0;
let transcribeId = 0;   // guards against stale responses (see transcribeCurrent)

/* ------------------------------------------------------------- server status */

async function checkServer() {
  try {
    const resp = await fetch(ROOT + "api/health");
    const info = await resp.json();
    modelName.textContent = info.model_id || modelName.textContent;
    serverStatus.textContent = info.model_loaded
      ? formatMsg("model_ready", { device: info.device })
      : t("model_loading");
    if (info.backend === "whisper") {
      enforcedLang.textContent = " · " + formatMsg("whisper_language", {
        lang: lang === "de" ? "Deutsch" : "English",
      });
      enforcedLang.classList.remove("hidden");
    } else {
      enforcedLang.textContent = "";
      enforcedLang.classList.add("hidden");
    }
  } catch {
    serverStatus.textContent = t("server_unreachable");
  }
}
// checkServer() is (re-)run by applyLang() at startup and on language switch.

/* ------------------------------------------------------------ status messages */

let lastStatus = null;  // {key, params, kind} — kept so applyLang() can re-translate it

function setStatus(key, params = null, kind = "info") {
  lastStatus = key ? { key, params, kind } : null;
  const message = key ? formatMsg(key, params) : "";
  statusEl.textContent = message;
  statusEl.className = "status " + kind + (message ? "" : " hidden");
}

/* ------------------------------------------------------------- audio source */

function formatBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " kB";
  return (n / (1024 * 1024)).toFixed(1) + " MB";
}

let sourceInfoState = null;  // {label, labelKey, bytes, duration}

function setSource(blob, label, labelKey = null) {
  audioBlob = blob;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(blob);
  player.src = objectUrl;
  player.classList.remove("hidden");
  sourceInfoState = { label, labelKey, bytes: blob.size, duration: null };
  refreshSourceInfo();
  transcribeBtn.classList.remove("hidden");
  transcribeCurrent();
}

function refreshSourceInfo() {
  if (!sourceInfoState) return;
  const label = sourceInfoState.labelKey ? t(sourceInfoState.labelKey) : sourceInfoState.label;
  let text = `${label} · ${formatBytes(sourceInfoState.bytes)}`;
  if (sourceInfoState.duration != null) text += ` · ${sourceInfoState.duration.toFixed(1)} s`;
  sourceInfo.textContent = text;
}

player.addEventListener("loadedmetadata", () => {
  if (isFinite(player.duration) && sourceInfoState) {
    sourceInfoState.duration = player.duration;
    refreshSourceInfo();
  }
});

/* -------------------------------------------------------------------- upload */

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (file) setSource(file, file.name);
  fileInput.value = "";
});

/* -------------------------------------------------------- microphone recording */

recordBtn.addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
  } else {
    startRecording();
  }
});

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("rec_https_required", null, "error");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    setStatus("mic_denied", { msg: err.message }, "error");
    return;
  }

  recChunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.addEventListener("dataavailable", (e) => {
    if (e.data.size) recChunks.push(e.data);
  });
  mediaRecorder.addEventListener("stop", () => {
    stream.getTracks().forEach((track) => track.stop());
    clearInterval(recTimerId);
    recordTimer.classList.add("hidden");
    recordBtn.classList.remove("danger");
    updateRecordBtnLabel();
    const blob = new Blob(recChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    setSource(blob, null, "source_mic");
  });
  mediaRecorder.start();

  recSeconds = 0;
  updateTimer();
  recTimerId = setInterval(() => { recSeconds += 1; updateTimer(); }, 1000);
  recordTimer.classList.remove("hidden");
  recordBtn.classList.add("danger");
  updateRecordBtnLabel();
  setStatus("recording_hint", null, "info");
}

function updateRecordBtnLabel() {
  const recording = mediaRecorder && mediaRecorder.state === "recording";
  recordBtn.innerHTML = recording
    ? "&#9209; " + t("stop_recording")
    : "&#127908; " + t("record_microphone");
}

function updateTimer() {
  const m = Math.floor(recSeconds / 60);
  const s = recSeconds % 60;
  recordTimer.textContent = `${m}:${String(s).padStart(2, "0")}`;
}

/* -------------------------------------------------------------- transcription */

transcribeBtn.addEventListener("click", transcribeCurrent);

async function transcribeCurrent() {
  if (!audioBlob) return;
  setStatus("transcribing", null, "busy");
  editBtn.classList.add("hidden");
  copyBtn.classList.add("hidden");
  transcriptEl.textContent = "";
  setCurrentWordEl(null);
  words = [];
  wordEls = [];

  const started = Date.now();
  const myId = ++transcribeId;
  try {
    const resp = await fetch(ROOT + "api/transcribe?language=" + encodeURIComponent(lang), {
      method: "POST",
      headers: { "Content-Type": audioBlob.type || "application/octet-stream" },
      body: audioBlob,
    });
    if (myId !== transcribeId) return;  // a newer transcription was started
    if (!resp.ok) {
      // HTTP/2 responses can have an empty statusText (e.g. a 504 from a
      // reverse proxy), so fall back to the numeric status code.
      let detail = resp.statusText || "HTTP " + resp.status;
      try {
        const data = await resp.json();
        if (data.detail) detail = data.detail;
      } catch { /* ignore */ }
      throw new Error(detail);
    }
    const data = await resp.json();
    words = data.words || [];
    renderTranscript();
    const seconds = ((Date.now() - started) / 1000).toFixed(1);
    if (words.length) {
      setStatus("done_in", { seconds }, "info");
    } else {
      setStatus("done_no_speech", null, "info");
    }
  } catch (err) {
    if (myId === transcribeId) {
      setStatus("transcribe_failed", { detail: err.message }, "error");
    }
  }
}

function renderTranscript() {
  setEditMode(false);
  transcriptRendered = true;
  transcriptEl.innerHTML = "";
  wordEls = [];
  for (const w of words) {
    const span = document.createElement("span");
    span.className = "word";
    span.textContent = w.word;
    span.dataset.start = w.start;
    span.title = `${fmtTime(w.start)} → ${fmtTime(w.end)}`;
    transcriptEl.appendChild(span);
    transcriptEl.appendChild(document.createTextNode(" "));
    wordEls.push(span);
  }
  if (!words.length) transcriptEl.textContent = t("empty_transcript");
  editBtn.classList.toggle("hidden", !words.length);
  copyBtn.classList.toggle("hidden", !words.length);
}

function fmtTime(time) {
  const m = Math.floor(time / 60);
  const s = (time % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

/* --------------------------------------------- click a word → jump in audio */

transcriptEl.addEventListener("click", (e) => {
  if (editMode) return;
  const span = e.target.closest(".word");
  if (!span) return;
  player.currentTime = parseFloat(span.dataset.start);
  player.play();
});

/* ------------------------------------- highlight the word being played back */

player.addEventListener("timeupdate", () => {
  if (editMode || !words.length) return;
  const time = player.currentTime;
  let idx = -1;
  for (let i = 0; i < words.length; i += 1) {
    if (words[i].start <= time + 0.05) idx = i;
    else break;
  }
  // Drop the highlight during long silences.
  if (idx >= 0 && time - words[idx].end > 1.0) idx = -1;
  setCurrentWordEl(idx >= 0 ? wordEls[idx] : null);
});

function setCurrentWordEl(el) {
  if (currentWordEl === el) return;
  if (currentWordEl) currentWordEl.classList.remove("current");
  currentWordEl = el;
  if (currentWordEl) {
    currentWordEl.classList.add("current");
    currentWordEl.scrollIntoView({ block: "nearest" });
  }
}

/* ---------------------------------------------------------------- edit mode */

editBtn.addEventListener("click", () => setEditMode(!editMode));

function setEditMode(on) {
  editMode = on;
  transcriptEl.contentEditable = on ? "true" : "false";
  transcriptEl.classList.toggle("editing", on);
  updateEditBtnLabel();
  editHint.classList.toggle("hidden", !on);
  if (on) {
    setCurrentWordEl(null);
    transcriptEl.focus();
  }
}

function updateEditBtnLabel() {
  editBtn.innerHTML = editMode ? "&#9989; " + t("done_editing") : "&#9999;&#65039; " + t("edit");
}

copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcriptEl.innerText);
    setStatus("copied", null, "info");
  } catch {
    setStatus("copy_denied", null, "error");
  }
});

/* --------------------------------------------------------------------- init */

applyLang();   // applies the saved language (German by default) and checks the server
