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

let audioBlob = null;
let objectUrl = null;
let words = [];        // [{word, start, end}, ...] sorted by start
let wordEls = [];      // matching <span> elements
let currentWordEl = null;
let editMode = false;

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
    serverStatus.textContent = info.model_loaded
      ? `model ready (${info.device})`
      : "model is still loading — the first transcription may take a moment";
  } catch {
    serverStatus.textContent = "server unreachable";
  }
}
checkServer();

/* ------------------------------------------------------------ status messages */

function setStatus(message, kind = "info") {
  statusEl.textContent = message || "";
  statusEl.className = "status " + kind + (message ? "" : " hidden");
}

/* ------------------------------------------------------------- audio source */

function formatBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " kB";
  return (n / (1024 * 1024)).toFixed(1) + " MB";
}

function setSource(blob, label) {
  audioBlob = blob;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(blob);
  player.src = objectUrl;
  player.classList.remove("hidden");
  sourceInfo.textContent = `${label} · ${formatBytes(blob.size)}`;
  transcribeBtn.classList.remove("hidden");
  transcribeCurrent();
}

player.addEventListener("loadedmetadata", () => {
  if (isFinite(player.duration)) {
    sourceInfo.textContent += ` · ${player.duration.toFixed(1)} s`;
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
    setStatus("Microphone recording requires HTTPS (or localhost). " +
              "Please upload an audio file instead.", "error");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    setStatus("Microphone access was denied: " + err.message, "error");
    return;
  }

  recChunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.addEventListener("dataavailable", (e) => {
    if (e.data.size) recChunks.push(e.data);
  });
  mediaRecorder.addEventListener("stop", () => {
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(recTimerId);
    recordTimer.classList.add("hidden");
    recordBtn.innerHTML = "&#127908; Record microphone";
    recordBtn.classList.remove("danger");
    const blob = new Blob(recChunks, { type: mediaRecorder.mimeType || "audio/webm" });
    setSource(blob, "Microphone recording");
  });
  mediaRecorder.start();

  recSeconds = 0;
  updateTimer();
  recTimerId = setInterval(() => { recSeconds += 1; updateTimer(); }, 1000);
  recordTimer.classList.remove("hidden");
  recordBtn.innerHTML = "&#9209; Stop recording";
  recordBtn.classList.add("danger");
  setStatus("Recording… click “Stop recording” when you are done.", "info");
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
  setStatus("Transcribing… this can take a while for long files.", "busy");
  editBtn.classList.add("hidden");
  copyBtn.classList.add("hidden");
  transcriptEl.textContent = "";
  setCurrentWordEl(null);
  words = [];
  wordEls = [];

  const started = Date.now();
  const myId = ++transcribeId;
  try {
    const resp = await fetch(ROOT + "api/transcribe", {
      method: "POST",
      headers: { "Content-Type": audioBlob.type || "application/octet-stream" },
      body: audioBlob,
    });
    if (myId !== transcribeId) return;  // a newer transcription was started
    if (!resp.ok) {
      let detail = resp.statusText;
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
    setStatus(
      words.length
        ? `Done in ${seconds} s. Click any word to jump to that point in the audio.`
        : "Done, but no speech was detected in the audio.",
      "info"
    );
  } catch (err) {
    if (myId === transcribeId) {
      setStatus("Transcription failed: " + err.message, "error");
    }
  }
}

function renderTranscript() {
  setEditMode(false);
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
  if (!words.length) transcriptEl.textContent = "(empty transcript)";
  editBtn.classList.toggle("hidden", !words.length);
  copyBtn.classList.toggle("hidden", !words.length);
}

function fmtTime(t) {
  const m = Math.floor(t / 60);
  const s = (t % 60).toFixed(1).padStart(4, "0");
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
  const t = player.currentTime;
  let idx = -1;
  for (let i = 0; i < words.length; i += 1) {
    if (words[i].start <= t + 0.05) idx = i;
    else break;
  }
  // Drop the highlight during long silences.
  if (idx >= 0 && t - words[idx].end > 1.0) idx = -1;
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
  editBtn.innerHTML = on ? "&#9989; Done editing" : "&#9999;&#65039; Edit";
  editHint.classList.toggle("hidden", !on);
  if (on) {
    setCurrentWordEl(null);
    transcriptEl.focus();
  }
}

copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcriptEl.innerText);
    setStatus("Transcript copied to the clipboard.", "info");
  } catch {
    setStatus("Could not copy — clipboard access was denied by the browser.", "error");
  }
});