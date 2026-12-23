import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  browserSpeechSupported,
  health,
  startLiveSpeech,
  startRecording,
  transcribe,
  translate,
  type TranslateResult,
} from "./api.ts";
import { Avatar } from "./avatar.ts";
import { VrmAvatar, type Nmm } from "./vrmAvatar.ts";
import { registerSigns, signGlosses } from "./lexicon.ts";
import { parseCapturedSigns } from "./capturedsigns.ts";
import { multiWordSigns, settledCount } from "./livechunk.ts";
import { extendTimeline, REST, sample, segmentAt, type Timeline } from "./timeline.ts";
import { manifestGlosses, missingGlosses, parseManifest, planVideoSequence, type PlannedSegment, type SignManifest } from "./signvideo.ts";
import { VideoPlayer } from "./videoplayer.ts";
import "./style.css";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const stage = $("stage");
const micBtn = $<HTMLButtonElement>("mic");
const micLabel = $("mic-label");
const micHint = $("mic-hint");
const interimEl = $("interim");
const textForm = $<HTMLFormElement>("text-form");
const textInput = $<HTMLInputElement>("text");
const speed = $<HTMLInputElement>("speed");
const speedValue = $<HTMLOutputElement>("speed-value");
const engineEl = $("engine");
const replayBtn = $<HTMLButtonElement>("replay");
const statusEl = $("status");
const transcriptEl = $("transcript");
const glossEl = $("gloss");
const captionEl = $("caption");
const modeSel = $<HTMLSelectElement>("mode");
const modeNote = $("mode-note");
const vocabEl = $("vocab");
vocabEl.textContent = signGlosses().join(", ");

// ---- 3D scene ----
// Transparent canvas so the stage's CSS background shows through.
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(devicePixelRatio);
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 20);
camera.position.set(0, 1.35, 2.1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 1.3, 0);
controls.update();
scene.add(new THREE.HemisphereLight(0xffffff, 0x99aabb, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
sun.position.set(1, 3, 2);
scene.add(sun);
const floor = new THREE.Mesh(new THREE.CircleGeometry(1.2, 48), new THREE.MeshStandardMaterial({ color: 0xd5dde3 }));
floor.rotation.x = -Math.PI / 2;
floor.position.y = 0.83;
scene.add(floor);

interface Signer {
  root: THREE.Object3D;
  apply(pose: ReturnType<typeof sample>): void;
  update(dt: number, nmm?: Nmm): void;
}

// Nothing is shown until the VRM arrives; the procedural avatar is only a fallback if it fails.
let avatar: Signer | undefined;
const loadingEl = $("avatar-loading");
floor.visible = false;

function avatarLoaded() {
  loadingEl.hidden = true;
  floor.visible = true;
}

VrmAvatar.load("/avatar.vrm", (f) => (loadingEl.textContent = `Loading avatar… ${Math.round(f * 100)}%`))
  .then((vrm) => {
    avatarLoaded();
    avatar = vrm;
    scene.add(vrm.root);
    vrm.apply({ right: REST, left: REST });
    vrm.lookAt(camera);
    floor.position.y = 0;
    const faceY = vrm.eyeHeight;
    controls.target.set(0, faceY - 0.4, 0);
    camera.position.set(0, faceY - 0.3, 2.05);
    controls.update();
  })
  .catch((err) => {
    console.warn("VRM avatar not loaded, using the procedural avatar:", err);
    avatarLoaded();
    const fallback = new Avatar();
    fallback.apply({ right: REST, left: REST });
    scene.add(fallback.root);
    avatar = fallback;
  });

function resize() {
  const { clientWidth: w, clientHeight: h } = stage;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(stage);

// ---- Playback ----
type Mode = "avatar" | "video";
const MANIFEST_URL = "/signs/manifest.json";
let mode: Mode = "avatar";
let manifest: SignManifest | undefined;
let timeline: Timeline | undefined;
let playhead = 0;
let last = performance.now();
const nmmByItem = new Map<number, Nmm>();

const videoPlayer = new VideoPlayer($("video-stage"), new URL(MANIFEST_URL, location.href).href, onVideoSegment);

function onVideoSegment(seg: PlannedSegment | undefined) {
  for (const chip of glossEl.children) {
    const el = chip as HTMLElement;
    const on = seg?.item === Number(el.dataset.item);
    el.classList.toggle("active", on);
    if (on && seg.kind !== "sign") el.classList.add(seg.kind);
  }
  captionEl.textContent = !seg
    ? ""
    : seg.kind === "spelled"
      ? `${seg.label} (spelling)`
      : seg.kind === "missing"
        ? `${seg.label} (no video)`
        : seg.label;
}

/** Facial marker for the sign at the playhead, held briefly across the gaps between signs. */
function nmmAt(time: number): Nmm | undefined {
  const seg = timeline?.segments.find((s) => time >= s.start - 0.15 && time <= s.end + 0.25);
  return seg ? nmmByItem.get(seg.item) : undefined;
}

const MAX_CHIPS = 40;
const MAX_HISTORY = 50;
let itemCount = 0;
let history: TranslateResult[] = [];

/** Replaces whatever is showing with a new translation. */
function play(result: TranslateResult) {
  timeline = undefined;
  itemCount = 0;
  history = [];
  nmmByItem.clear();
  videoPlayer.stop();
  glossEl.replaceChildren();
  transcriptEl.textContent = "";
  setStatus("");
  enqueue(result);
  if (!result.gloss.length) setStatus("Nothing to sign.");
}

/** Appends a translation to the signing queue; the signer keeps going without restarting. */
function enqueue(result: TranslateResult) {
  if (result.text) {
    const prev = transcriptEl.textContent ?? "";
    transcriptEl.textContent = `${prev} ${result.text}`.trim().slice(-400);
  }
  if (!result.gloss.length) return;
  history = [...history, result].slice(-MAX_HISTORY);
  const offset = itemCount;
  itemCount += result.gloss.length;
  result.signs?.forEach((s, i) => s.nmm && nmmByItem.set(offset + i, s.nmm));
  glossEl.append(
    ...result.gloss.map((g, i) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.dataset.item = String(offset + i);
      chip.textContent = g;
      const nmm = result.signs?.[i]?.nmm;
      if (nmm) {
        chip.dataset.nmm = nmm;
        chip.title = nmm;
      }
      return chip;
    }),
  );
  while (glossEl.children.length > MAX_CHIPS) glossEl.firstElementChild?.remove();
  replayBtn.disabled = false;

  if (mode === "video" && manifest) {
    const plan = planVideoSequence(result.gloss, manifest, offset);
    const missing = missingGlosses(plan);
    if (missing.length) setStatus(`No signer video yet for: ${missing.join(", ")}`);
    videoPlayer.enqueue(plan, Number(speed.value));
    return;
  }
  const next = extendTimeline(timeline, result.gloss, offset, playhead);
  timeline = next.timeline;
  if (next.restart) playhead = 0;
}

/** Clears a "working…" status once a result has arrived, leaving any other message alone. */
function doneWorking() {
  if (statusEl.textContent?.endsWith("…") && !statusEl.classList.contains("error")) setStatus("");
}

/** Speeds playback up a little when the signer falls behind the speaker. */
function catchUp(): number {
  if (!timeline) return 1;
  const backlog = timeline.duration - playhead;
  return backlog > 4 ? Math.min(1.5, 1 + (backlog - 4) / 8) : 1;
}

function setMode(next: Mode) {
  mode = next;
  localStorage.setItem("siglang.mode", next);
  modeSel.value = next;
  const video = next === "video";
  $("video-stage").hidden = !video;
  renderer.domElement.style.display = video ? "none" : "";
  vocabEl.textContent = (video && manifest ? manifestGlosses(manifest) : signGlosses()).join(", ");
  videoPlayer.stop();
  if (video && manifest) videoPlayer.prefetch([...manifest.clips.values(), ...manifest.letters.values()]);
  timeline = undefined;
  captionEl.textContent = "";
  const shown = history;
  if (shown.length) {
    play(shown[0]);
    for (const r of shown.slice(1)) enqueue(r);
  }
}

modeSel.onchange = () => setMode(modeSel.value as Mode);
function setSpeed(value: string) {
  speed.value = value;
  speedValue.value = `${Number(speed.value).toFixed(2)}×`;
  videoPlayer.setRate(Number(speed.value));
  localStorage.setItem("siglang.speed", speed.value);
}
speed.oninput = () => setSpeed(speed.value);
setSpeed(localStorage.getItem("siglang.speed") ?? speed.value);

fetch(MANIFEST_URL)
  .then(async (r) => {
    if (!r.ok || !(r.headers.get("content-type") ?? "").includes("json")) throw new Error("no manifest");
    const m = parseManifest(await r.json());
    if (!m.clips.size) throw new Error("empty manifest");
    manifest = m;
    modeNote.textContent = `${m.clips.size} signs${m.signer ? ` · signer: ${m.signer}` : ""}. Words without a video show a text card.`;
    if (localStorage.getItem("siglang.mode") === "video") setMode("video");
  })
  .catch(() => {
    modeSel.options[1].disabled = true;
    modeNote.textContent = "Signer videos: none yet. Add clips to web/public/signs/ (see README there).";
  });

// Avatar signs captured from signer videos (tools/extract_avatar_signs.py) replace hand-authored ones.
// signs/avatar-signs.local.json is optional and git-ignored: signs being tried out on this machine only.
async function loadCapturedSigns(url: string) {
  try {
    const r = await fetch(url);
    if (!r.ok || !(r.headers.get("content-type") ?? "").includes("json")) return;
    const signs = parseCapturedSigns(await r.json());
    if (!signs.length) return;
    registerSigns(signs);
    if (mode === "avatar") vocabEl.textContent = signGlosses().join(", ");
  } catch {
    // No such file, or not sign data: keep the signs we have.
  }
}
loadCapturedSigns("/avatar-signs.json").then(() => loadCapturedSigns("/signs/avatar-signs.local.json"));

function updateHighlight() {
  const seg = timeline && segmentAt(timeline, playhead);
  for (const chip of glossEl.children) {
    const el = chip as HTMLElement;
    el.classList.toggle("active", seg?.item === Number(el.dataset.item));
    if (seg?.item === Number(el.dataset.item) && seg.fingerspelled) el.classList.add("spelled");
  }
  captionEl.textContent = seg ? (seg.fingerspelled ? `${seg.label} (spelling)` : seg.label) : "";
}

function frame(now: number) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (timeline && playhead <= timeline.duration) {
    playhead += dt * Number(speed.value) * catchUp();
    avatar?.apply(sample(timeline, playhead));
    updateHighlight();
  }
  avatar?.update(dt, timeline && playhead <= timeline.duration ? nmmAt(playhead) : undefined);
  if (mode === "avatar") renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

replayBtn.onclick = () => {
  if (mode === "video") videoPlayer.replay();
  else playhead = 0;
};

// ---- Input ----
function setStatus(msg: string, error = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("error", error);
}

textForm.onsubmit = async (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text) return;
  try {
    setStatus("Translating…");
    const result = await translate(text);
    textInput.value = "";
    if (live) enqueue(result);
    else play(result);
    doneWorking();
  } catch (err) {
    setStatus(String(err), true);
  }
};

// ---- Microphone (one toggle, like a call app) ----
// "live": browser speech recognition, signs while you talk.
// "record": no browser recognition, so record a clip and send it to the server's Whisper on mic-off.
type MicMode = "live" | "record" | "none";
let micMode: MicMode = browserSpeechSupported() ? "live" : "none";

const MIC_HINTS: Record<MicMode, { off: string; on: string }> = {
  live: { off: "Click to talk. Signing follows as you speak.", on: "Signing follows a few words behind you. Click to stop." },
  record: { off: "Click to talk, click again to sign it.", on: "Click again to sign what you said." },
  none: { off: "Voice needs Chrome or Edge. Typing still works.", on: "" },
};

function setMic(on: boolean) {
  micBtn.setAttribute("aria-pressed", String(on));
  micBtn.setAttribute("aria-label", on ? "Turn microphone off" : "Turn microphone on");
  micLabel.textContent = on ? (micMode === "live" ? "Listening" : "Recording") : "Microphone off";
  micHint.textContent = MIC_HINTS[micMode][on ? "on" : "off"];
  micBtn.disabled = micMode === "none";
}

let recording: { stop: () => Promise<Blob> } | undefined;

async function toggleRecording() {
  if (!recording) {
    recording = await startRecording();
    setMic(true);
    return;
  }
  const rec = recording;
  recording = undefined;
  setMic(false);
  micBtn.classList.add("busy");
  setStatus("Transcribing and translating…");
  try {
    play(await transcribe(await rec.stop()));
    doneWorking();
  } finally {
    micBtn.classList.remove("busy");
  }
}

micBtn.onclick = async () => {
  if (micBtn.classList.contains("busy")) return;
  try {
    if (micMode === "live") {
      if (live) stopLive();
      else startLive();
    } else if (micMode === "record") {
      await toggleRecording();
    }
  } catch (err) {
    recording = undefined;
    setMic(false);
    setStatus(String(err), true);
  }
};

// Teams-style shortcut: M toggles the mic when you're not typing.
document.addEventListener("keydown", (e) => {
  const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement;
  if (e.key.toLowerCase() === "m" && !typing && !e.ctrlKey && !e.metaKey && !e.altKey && !micBtn.disabled) {
    e.preventDefault();
    micBtn.click();
  }
});

// ---- Hands-free live mode ----
let live: { stop: () => void } | undefined;
let liveQueue: Promise<void> = Promise.resolve();

function stopLive(msg = "") {
  live?.stop();
  live = undefined;
  setMic(false);
  interimEl.textContent = "";
  setStatus(msg, Boolean(msg));
}

// Streaming: while a phrase is still being spoken, send each run of words the recognizer has
// settled on (see livechunk.ts) instead of waiting for a pause.
const STREAM_MIN_WORDS = 2;
const STREAM_MAX_WAIT_MS = 900;
let sentWords = 0;
let lastSentAt = 0;

const words = (text: string) => text.split(/\s+/).filter(Boolean);

function sendLive(text: string) {
  lastSentAt = performance.now();
  // Translate chunks in parallel but sign them in the order they were spoken.
  const pending = translate(text);
  liveQueue = liveQueue.then(async () => {
    try {
      enqueue(await pending);
    } catch (err) {
      setStatus(String(err), true);
    }
  });
}

function startLive() {
  sentWords = 0;
  live = startLiveSpeech({
    onInterim: (text) => {
      interimEl.textContent = text;
      const w = words(text);
      const glosses = manifest ? [...signGlosses(), ...manifestGlosses(manifest)] : signGlosses();
      const stable = settledCount(w, multiWordSigns(glosses));
      const waiting = stable - sentWords;
      if (waiting >= STREAM_MIN_WORDS || (waiting > 0 && performance.now() - lastSentAt > STREAM_MAX_WAIT_MS)) {
        sendLive(w.slice(sentWords, stable).join(" "));
        sentWords = stable;
      }
    },
    onPhrase: (text) => {
      const rest = words(text).slice(sentWords).join(" ");
      sentWords = 0;
      interimEl.textContent = "";
      if (rest) sendLive(rest);
    },
    onError: (msg) => stopLive(msg),
  });
  setMic(true);
  setStatus("");
}

setMic(false);

health()
  .then((h) => {
    if (micMode === "none" && h.transcription) micMode = "record";
    setMic(false);
    const voice = micMode === "live" ? "browser speech recognition" : micMode === "record" ? "Azure Whisper" : "unavailable";
    engineEl.textContent = `Voice: ${voice} · Translation: ${h.llm ? "Azure OpenAI" : "word rules"}`;
  })
  .catch(() => setStatus("Can't reach the SigLang server on :8080. Start it with `go run .` in server/, then reload.", true));
