export type { Nmm } from "./vrmAvatar.ts";
import type { Nmm } from "./vrmAvatar.ts";

export interface SignToken {
  gloss: string;
  /** Non-manual marker (facial/head grammar) that accompanies this sign. */
  nmm?: Nmm;
}

export interface TranslateResult {
  text: string;
  gloss: string[];
  signs?: SignToken[];
}

async function parse<T>(res: Response): Promise<T> {
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `HTTP ${res.status}`);
  return body as T;
}

export async function health(): Promise<{ transcription: boolean; llm: boolean }> {
  return parse(await fetch("/api/health"));
}

export async function translate(text: string): Promise<TranslateResult> {
  return parse(
    await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }),
  );
}

export async function transcribe(audio: Blob): Promise<TranslateResult> {
  const ext = audio.type.includes("mp4") ? "mp4" : audio.type.includes("ogg") ? "ogg" : "webm";
  const form = new FormData();
  form.append("audio", audio, `speech.${ext}`);
  return parse(await fetch("/api/transcribe", { method: "POST", body: form }));
}

/** Records microphone audio until stop() is called. */
export async function startRecording(): Promise<{ stop: () => Promise<Blob> }> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const type = ["audio/webm", "audio/mp4", "audio/ogg"].find((t) => MediaRecorder.isTypeSupported(t));
  const rec = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
  const chunks: Blob[] = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.start();
  return {
    stop: () =>
      new Promise((resolve) => {
        rec.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          resolve(new Blob(chunks, { type: rec.mimeType }));
        };
        rec.stop();
      }),
  };
}

type SpeechResultLike = ArrayLike<{ transcript: string }> & { isFinal: boolean };

interface SpeechRecognitionLike {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((e: { resultIndex: number; results: ArrayLike<SpeechResultLike> }) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

/** Browser speech recognition (Chrome/Edge/Safari), used when the server has no transcription model. */
export function browserSpeechSupported(): boolean {
  const w = window as unknown as Record<string, unknown>;
  return Boolean(w.SpeechRecognition ?? w.webkitSpeechRecognition);
}

function newRecognizer(): SpeechRecognitionLike {
  const w = window as unknown as Record<string, new () => SpeechRecognitionLike>;
  return new (w.SpeechRecognition ?? w.webkitSpeechRecognition)();
}

export interface LiveSpeechHandlers {
  /** A finished phrase (the speaker paused). */
  onPhrase: (text: string) => void;
  /** Words recognised so far in the phrase still being spoken. */
  onInterim: (text: string) => void;
  onError: (message: string) => void;
}

const FATAL_SPEECH_ERRORS = new Set(["not-allowed", "service-not-allowed", "audio-capture", "language-not-supported"]);

/** Listens continuously and reports each phrase as soon as the speaker pauses. */
export function startLiveSpeech(h: LiveSpeechHandlers, lang = "en-KE"): { stop: () => void } {
  const rec = newRecognizer();
  rec.lang = lang;
  rec.interimResults = true;
  rec.continuous = true;
  let active = true;
  rec.onresult = (e) => {
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      const text = r[0].transcript.trim();
      if (r.isFinal) {
        if (text) h.onPhrase(text);
      } else {
        interim += `${text} `;
      }
    }
    h.onInterim(interim.trim());
  };
  rec.onerror = (e) => {
    if (FATAL_SPEECH_ERRORS.has(e.error)) {
      active = false;
      h.onError(`Speech recognition: ${e.error}`);
    }
  };
  // Browsers end recognition after silence or ~1 minute; keep it going until stop().
  rec.onend = () => {
    if (!active) return;
    try {
      rec.start();
    } catch {
      active = false;
      h.onError("Speech recognition stopped");
    }
  };
  rec.start();
  return {
    stop: () => {
      active = false;
      rec.stop();
    },
  };
}
