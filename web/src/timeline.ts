import * as THREE from "three";
import { HANDSHAPES } from "./handshapes.ts";
import { fingerspell, getSign, LOC } from "./lexicon.ts";
import type { Curl, HandPose, Handshape, SignClip, Vec3 } from "./types.ts";

export interface ResolvedShape {
  thumb: number;
  thumbOut: number;
  spread: number;
  fingers: Vec3[]; // 4 x [knuckle, middle, tip]
}

export interface ResolvedPose {
  pos: Vec3;
  /** 0 = `pos` is the wrist, 1 = `pos` is the middle knuckle (see HandPose.at); blends between poses. */
  knuckle?: number;
  rot: THREE.Quaternion;
  shape: ResolvedShape;
}

export interface Frame {
  time: number;
  right: ResolvedPose;
  left: ResolvedPose;
  /** A waypoint the hands pass through without stopping; hand shape and orientation ignore it. */
  via?: boolean;
}

export interface Segment {
  label: string;
  /** Index into the gloss list this segment came from. */
  item: number;
  fingerspelled: boolean;
  start: number;
  end: number;
}

export interface Timeline {
  frames: Frame[];
  segments: Segment[];
  duration: number;
}

const LEAD_IN = 0.35;
const GAP_BETWEEN_SIGNS = 0.22;
const GAP_BETWEEN_LETTERS = 0.1;
const LEAD_OUT = 0.45;
// Hands travelling to or from rest swing this far forward (m) so they arc around the hips and belly.
// The swing fades out for poses between these heights: hands up by the head aren't passing either.
const REST_SWING = 0.08;
const SWING_FULL_BELOW = 1.3;
const SWING_NONE_ABOVE = 1.5;
// The lead-in, lead-out and gaps above are minimums: hands with far to go take longer (m/s).
const TRANSITION_SPEED = 1.3;
const DEG = Math.PI / 180;
// Keyframes closer together than this (s) blend linearly instead of easing.
const EASE_MIN_GAP = 0.15;

const curl3 = (c: Curl): Vec3 => (typeof c === "number" ? [c, c, c] : [...c]);

export function resolveShape(shape: string | Handshape): ResolvedShape {
  const hs = typeof shape === "string" ? HANDSHAPES[shape] ?? HANDSHAPES.relaxed : shape;
  return {
    thumb: hs.thumb,
    thumbOut: hs.thumbOut ?? 0,
    spread: hs.spread ?? 0,
    fingers: hs.fingers.map(curl3),
  };
}

function resolvePose(p: HandPose): ResolvedPose {
  const r = p.rot ?? [0, 0, 0];
  const rot = new THREE.Quaternion().setFromEuler(new THREE.Euler(r[0] * DEG, r[1] * DEG, r[2] * DEG, "XYZ"));
  return { pos: [...p.pos], knuckle: p.at === "knuckle" ? 1 : 0, rot, shape: resolveShape(p.shape) };
}

// Arms hanging: fingers down, palm toward the thigh, thumb forward.
export const REST: ResolvedPose = resolvePose({ pos: LOC.rest, rot: [180, -90, 0], shape: "relaxed" });

/** Expands a gloss sequence into clips, fingerspelling glosses that have no sign. */
export function glossToClips(gloss: string[]): { label: string; item: number; fingerspelled: boolean; clip: SignClip }[] {
  const out: { label: string; item: number; fingerspelled: boolean; clip: SignClip }[] = [];
  gloss.forEach((g, item) => {
    const sign = getSign(g);
    if (sign) {
      out.push({ label: g, item, fingerspelled: false, clip: sign });
      return;
    }
    for (const clip of fingerspell(g.replace(/-/g, ""))) {
      out.push({ label: clip.gloss, item, fingerspelled: true, clip });
    }
  });
  return out;
}

type Hands = Pick<Frame, "right" | "left">;

/** Time for the hands to get from one pose to another: `minimum`, or longer if either has far to go. */
function travelTime(a: Hands, b: Hands, minimum: number): number {
  const far = Math.max(Math.hypot(...sub3(a.right.pos, b.right.pos)), Math.hypot(...sub3(a.left.pos, b.left.pos)));
  return Math.max(minimum, far / TRANSITION_SPEED);
}

export function buildTimeline(gloss: string[], itemOffset = 0): Timeline {
  const rest: Frame = { time: 0, right: REST, left: REST };
  const frames: Frame[] = [];
  const segments: Segment[] = [];
  const end = layoutClips(frames, segments, rest, LEAD_IN, gloss, itemOffset);
  if (frames.length) frames.unshift(rest, swing(rest, frames[0]));
  else frames.push(rest);
  const t = end + travelTime(frames[frames.length - 1], rest, LEAD_OUT);
  returnToRest(frames, t);
  return { frames, segments, duration: t };
}

/** Ends the timeline at rest, swinging out in front of the body on the way down. */
function returnToRest(frames: Frame[], t: number) {
  const rest: Frame = { time: t, right: REST, left: REST };
  const last = frames[frames.length - 1];
  if (last.right !== REST || last.left !== REST) frames.push(swing(last, rest));
  frames.push(rest);
}

/** A waypoint halfway between two frames, pushed forward, so the hands don't cut past the body. */
function swing(a: Frame, b: Frame): Frame {
  const mid = (p: ResolvedPose, q: ResolvedPose): ResolvedPose => {
    if (p.pos.every((v, i) => v === q.pos[i])) return p; // this hand isn't moving
    const pos = lerp3(p.pos, q.pos, 0.5);
    const high = Math.max(p.pos[1], q.pos[1]);
    const swung = Math.min(1, Math.max(0, (SWING_NONE_ABOVE - high) / (SWING_NONE_ABOVE - SWING_FULL_BELOW)));
    pos[2] = lerp(pos[2], Math.max(p.pos[2], q.pos[2]) + REST_SWING, swung);
    return { ...p, pos };
  };
  return { time: (a.time + b.time) / 2, right: mid(a.right, b.right), left: mid(a.left, b.left), via: true };
}

/**
 * Appends signs to a timeline that may be playing, without disturbing what is already on screen.
 * Returns a fresh timeline (and restart=true) if the old one has finished.
 */
export function extendTimeline(
  tl: Timeline | undefined,
  gloss: string[],
  itemOffset: number,
  playhead: number,
): { timeline: Timeline; restart: boolean } {
  if (!tl || playhead >= tl.duration) return { timeline: buildTimeline(gloss, itemOffset), restart: true };
  if (!gloss.length) return { timeline: tl, restart: false };

  const frames = tl.frames.slice(0, -1); // drop the trailing return-to-rest
  if (frames[frames.length - 1].via) frames.pop();
  const lastKept = frames[frames.length - 1];
  if (playhead > lastKept.time) {
    // Already relaxing toward rest: freeze the current pose so the hands continue from where they are.
    frames.push({ ...sample(tl, playhead), time: playhead });
  }
  const segments = [...tl.segments];
  const end = layoutClips(frames, segments, frames[frames.length - 1], GAP_BETWEEN_SIGNS, gloss, itemOffset);
  const t = end + travelTime(frames[frames.length - 1], { right: REST, left: REST }, LEAD_OUT);
  returnToRest(frames, t);
  return { timeline: { frames, segments, duration: t }, restart: false };
}

/**
 * Lays out the clips for `gloss` after the frame `from`, the first one at least `firstGap` later;
 * returns the end time of the last clip.
 */
function layoutClips(frames: Frame[], segments: Segment[], from: Frame, firstGap: number, gloss: string[], itemOffset: number): number {
  let prev: { item: number; fingerspelled: boolean } | undefined;
  let before: Hands = from;
  let t = from.time;
  const clips = glossToClips(gloss);
  if (!clips.length) return t + firstGap;

  for (const e of clips) {
    const entry = { ...e, item: e.item + itemOffset };
    const gap = !prev ? firstGap : prev.item === entry.item && entry.fingerspelled ? GAP_BETWEEN_LETTERS : GAP_BETWEEN_SIGNS;
    const kfs = [...entry.clip.keyframes].sort((a, b) => a.t - b.t);
    const firstR = kfs.find((k) => k.right)?.right;
    const firstL = kfs.find((k) => k.left)?.left;
    let lastR = firstR ? resolvePose(firstR) : REST;
    let lastL = firstL ? resolvePose(firstL) : REST;
    const start = t + travelTime(before, { right: lastR, left: lastL }, gap);
    for (const kf of kfs) {
      if (kf.right) lastR = resolvePose(kf.right);
      if (kf.left) lastL = resolvePose(kf.left);
      frames.push({ time: start + kf.t * entry.clip.duration, right: lastR, left: lastL });
    }
    t = start + entry.clip.duration;
    segments.push({ label: entry.label, item: entry.item, fingerspelled: entry.fingerspelled, start, end: t });
    prev = entry;
    before = frames[frames.length - 1];
  }
  return t;
}

const lerp = (a: number, b: number, u: number) => a + (b - a) * u;
const lerp3 = (a: Vec3, b: Vec3, u: number): Vec3 => [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
const smooth = (u: number) => u * u * (3 - 2 * u);
const sub3 = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const scale3 = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];

function lerpPose(a: ResolvedPose, b: ResolvedPose, u: number): ResolvedPose {
  return {
    pos: lerp3(a.pos, b.pos, u),
    knuckle: lerp(a.knuckle ?? 0, b.knuckle ?? 0, u),
    rot: a.rot.clone().slerp(b.rot, u),
    shape: {
      thumb: lerp(a.shape.thumb, b.shape.thumb, u),
      thumbOut: lerp(a.shape.thumbOut, b.shape.thumbOut, u),
      spread: lerp(a.shape.spread, b.shape.spread, u),
      fingers: a.shape.fingers.map((f, i) => lerp3(f, b.shape.fingers[i], u)),
    },
  };
}

/**
 * Velocity of one hand at frame j: zero where the motion stops or turns back (taps, holds, ends),
 * otherwise Catmull-Rom, capped so the curve doesn't overshoot the keyframes.
 */
function tangent(f: Frame[], j: number, hand: "right" | "left"): Vec3 {
  if (j <= 0 || j >= f.length - 1) return [0, 0, 0];
  const a = f[j - 1][hand].pos;
  const b = f[j][hand].pos;
  const c = f[j + 1][hand].pos;
  const d0 = sub3(b, a);
  const d1 = sub3(c, b);
  const dt0 = f[j].time - f[j - 1].time;
  const dt1 = f[j + 1].time - f[j].time;
  if (dot3(d0, d1) <= 0 || dt0 <= 0 || dt1 <= 0) return [0, 0, 0];
  const m = scale3(sub3(c, a), 1 / (dt0 + dt1));
  const speed = Math.hypot(...m);
  const cap = 3 * Math.min(Math.hypot(...d0) / dt0, Math.hypot(...d1) / dt1);
  return speed > cap ? scale3(m, cap / speed) : m;
}

function hermite(p0: Vec3, m0: Vec3, p1: Vec3, m1: Vec3, span: number, u: number): Vec3 {
  const u2 = u * u;
  const u3 = u2 * u;
  const h00 = 2 * u3 - 3 * u2 + 1;
  const h10 = u3 - 2 * u2 + u;
  const h01 = -2 * u3 + 3 * u2;
  const h11 = u3 - u2;
  return [0, 1, 2].map((i) => h00 * p0[i] + h10 * span * m0[i] + h01 * p1[i] + h11 * span * m1[i]) as Vec3;
}

export function sample(tl: Timeline, time: number): { right: ResolvedPose; left: ResolvedPose } {
  const f = tl.frames;
  if (time <= f[0].time) return f[0];
  for (let i = 1; i < f.length; i++) {
    if (time <= f[i].time) {
      const span = f[i].time - f[i - 1].time;
      if (span <= 0) return f[i];
      const u = (time - f[i - 1].time) / span;
      // Shape and orientation ease between real keyframes, skipping waypoints.
      const a = f[i - 1].via ? i - 2 : i - 1;
      const b = f[i].via ? i + 1 : i;
      // Ease in and out of authored keyframes; captured signs have many close keyframes, where
      // stopping at each one would stutter.
      const gap = f[b].time - f[a].time;
      const ku = gap >= EASE_MIN_GAP ? smooth((time - f[a].time) / gap) : (time - f[a].time) / gap;
      const pose = (hand: "right" | "left"): ResolvedPose => ({
        ...lerpPose(f[a][hand], f[b][hand], ku),
        pos: hermite(f[i - 1][hand].pos, tangent(f, i - 1, hand), f[i][hand].pos, tangent(f, i, hand), span, u),
      });
      return { right: pose("right"), left: pose("left") };
    }
  }
  return f[f.length - 1];
}

export function segmentAt(tl: Timeline, time: number): Segment | undefined {
  return tl.segments.find((s) => time >= s.start && time <= s.end);
}
