import type { HandPose, Keyframe, SignClip, Vec3 } from "./types.ts";

// PLACEHOLDER SIGNS: rough hand-authored approximations so the pipeline works end to end.
// They are NOT verified KSL. Replace with clips captured from Deaf KSL signers.

const p = (shape: string, pos: Vec3, rot: Vec3 = [0, 0, 0]): HandPose => ({ shape, pos, rot });
const k = (t: number, right?: HandPose, left?: HandPose): Keyframe => ({ t, right, left });
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

// Common wrist positions.
export const LOC = {
  rest: [0.24, 0.92, 0.05] as Vec3,
  neutral: [0.13, 1.2, 0.32] as Vec3,
  fingerspell: [0.17, 1.3, 0.3] as Vec3,
  chest: [0.02, 1.2, 0.2] as Vec3,
  chin: [0.02, 1.38, 0.18] as Vec3,
  mouth: [0.03, 1.42, 0.2] as Vec3,
  forehead: [0.1, 1.56, 0.14] as Vec3,
  temple: [0.12, 1.56, 0.14] as Vec3,
  ear: [0.14, 1.46, 0.08] as Vec3,
};

// Orientations (degrees).
const UP_OUT: Vec3 = [0, 0, 0]; // fingers up, palm forward
const UP_IN: Vec3 = [0, 180, 0]; // fingers up, palm toward body
const UP_MED: Vec3 = [0, -90, 0]; // fingers up, palm toward the other hand
const FWD_DOWN: Vec3 = [90, 0, 0]; // fingers forward, palm down
const FWD_UP: Vec3 = [90, 180, 0]; // fingers forward, palm up
const MED_DOWN: Vec3 = [90, 0, 90]; // fingers toward midline, palm down
const MED_UP: Vec3 = [-90, 0, 90]; // fingers toward midline, palm up
const SELF: Vec3 = [-90, 0, 0]; // fingers pointing at the signer

function circle(shape: string, centre: Vec3, rot: Vec3, r: number): Keyframe[] {
  return [0, 0.25, 0.5, 0.75, 1].map((t) => {
    const a = t * Math.PI * 2;
    return k(t, p(shape, add(centre, [r * Math.sin(a), r * Math.cos(a), 0]), rot));
  });
}

function both(t: number, shape: string, pos: Vec3, rot: Vec3): Keyframe {
  return k(t, p(shape, pos, rot), p(shape, pos, rot));
}

const SIGNS: SignClip[] = [
  { gloss: "HELLO", duration: 0.8, keyframes: [
    k(0, p("B", LOC.temple, [0, 0, 10])),
    k(1, p("B", [0.26, 1.5, 0.26], [0, 0, -10])),
  ] },
  { gloss: "THANK-YOU", duration: 0.9, keyframes: [
    k(0, p("B", LOC.chin, UP_IN)),
    k(0.2, p("B", LOC.chin, UP_IN)),
    k(1, p("B", [0.08, 1.26, 0.36], [60, 180, 0])),
  ] },
  { gloss: "PLEASE", duration: 1.0, keyframes: circle("B", LOC.chest, UP_IN, 0.04) },
  { gloss: "SORRY", duration: 1.0, keyframes: circle("S", LOC.chest, UP_IN, 0.04) },
  { gloss: "YES", duration: 0.9, keyframes: [
    k(0, p("S", LOC.neutral, UP_OUT)),
    k(0.33, p("S", add(LOC.neutral, [0, -0.03, 0]), [50, 0, 0])),
    k(0.66, p("S", LOC.neutral, UP_OUT)),
    k(1, p("S", add(LOC.neutral, [0, -0.03, 0]), [50, 0, 0])),
  ] },
  { gloss: "NO", duration: 0.8, keyframes: [
    k(0, p("noOpen", LOC.neutral, UP_MED)),
    k(0.33, p("noClosed", LOC.neutral, UP_MED)),
    k(0.66, p("noOpen", LOC.neutral, UP_MED)),
    k(1, p("noClosed", LOC.neutral, UP_MED)),
  ] },
  { gloss: "GOOD", duration: 0.8, keyframes: [
    k(0, p("B", LOC.chin, UP_IN)),
    k(1, p("B", [0.08, 1.22, 0.35], FWD_UP)),
  ] },
  { gloss: "BAD", duration: 0.8, keyframes: [
    k(0, p("B", LOC.chin, UP_IN)),
    k(1, p("B", [0.12, 1.18, 0.3], FWD_DOWN)),
  ] },
  { gloss: "MORNING", duration: 1.0, keyframes: [
    k(0, p("B", [0.12, 1.1, 0.33], UP_IN), p("B", [0.06, 1.12, 0.28], MED_DOWN)),
    k(1, p("B", [0.14, 1.3, 0.33], UP_IN), p("B", [0.06, 1.12, 0.28], MED_DOWN)),
  ] },
  { gloss: "NAME", duration: 0.9, keyframes: [
    k(0, p("H", [0.06, 1.28, 0.3], MED_DOWN), p("H", [0.06, 1.2, 0.3], MED_DOWN)),
    k(0.25, p("H", [0.06, 1.23, 0.3], MED_DOWN), p("H", [0.06, 1.2, 0.3], MED_DOWN)),
    k(0.6, p("H", [0.06, 1.28, 0.3], MED_DOWN), p("H", [0.06, 1.2, 0.3], MED_DOWN)),
    k(1, p("H", [0.06, 1.23, 0.3], MED_DOWN), p("H", [0.06, 1.2, 0.3], MED_DOWN)),
  ] },
  { gloss: "MY", duration: 0.6, keyframes: [
    k(0, p("B", add(LOC.chest, [0, 0, 0.04]), UP_IN)),
    k(0.5, p("B", LOC.chest, UP_IN)),
    k(1, p("B", LOC.chest, UP_IN)),
  ] },
  { gloss: "ME", duration: 0.6, keyframes: [
    k(0, p("index", [0.06, 1.24, 0.32], SELF)),
    k(0.5, p("index", [0.06, 1.24, 0.28], SELF)),
    k(1, p("index", [0.06, 1.24, 0.3], SELF)),
  ] },
  { gloss: "YOU", duration: 0.6, keyframes: [
    k(0, p("index", [0.12, 1.24, 0.24], FWD_DOWN)),
    k(1, p("index", [0.1, 1.26, 0.36], FWD_DOWN)),
  ] },
  { gloss: "WHAT", duration: 0.9, keyframes: [
    both(0, "open5", [0.2, 1.14, 0.3], FWD_UP),
    both(0.33, "open5", [0.24, 1.14, 0.3], FWD_UP),
    both(0.66, "open5", [0.2, 1.14, 0.3], FWD_UP),
    both(1, "open5", [0.24, 1.14, 0.3], FWD_UP),
  ] },
  { gloss: "WHERE", duration: 0.9, keyframes: [
    k(0, p("index", [0.14, 1.3, 0.3], [0, 0, 20])),
    k(0.33, p("index", [0.14, 1.3, 0.3], [0, 0, -20])),
    k(0.66, p("index", [0.14, 1.3, 0.3], [0, 0, 20])),
    k(1, p("index", [0.14, 1.3, 0.3], [0, 0, -20])),
  ] },
  // Knuckles meet at the midline (wrists a palm's length out to each side).
  { gloss: "HOW", duration: 0.9, keyframes: [
    both(0, "bentB", [0.11, 1.2, 0.3], MED_DOWN),
    both(1, "bentB", [0.12, 1.2, 0.34], MED_UP),
  ] },
  { gloss: "HELP", duration: 0.9, keyframes: [
    k(0, p("A", [0.06, 1.17, 0.3], UP_MED), p("B", [0.08, 1.1, 0.3], MED_UP)),
    k(1, p("A", [0.06, 1.29, 0.3], UP_MED), p("B", [0.08, 1.22, 0.3], MED_UP)),
  ] },
  { gloss: "LOVE", duration: 0.9, keyframes: [
    both(0, "S", [-0.05, 1.24, 0.24], [0, 180, -40]),
    both(0.5, "S", [-0.05, 1.24, 0.2], [0, 180, -40]),
    both(1, "S", [-0.05, 1.24, 0.2], [0, 180, -40]),
  ] },
  { gloss: "EAT", duration: 0.7, keyframes: [
    k(0, p("flatO", add(LOC.mouth, [0, -0.02, 0.04]), [-30, 180, 0])),
    k(0.33, p("flatO", LOC.mouth, [-30, 180, 0])),
    k(0.66, p("flatO", add(LOC.mouth, [0, -0.02, 0.04]), [-30, 180, 0])),
    k(1, p("flatO", LOC.mouth, [-30, 180, 0])),
  ] },
  { gloss: "DRINK", duration: 0.9, keyframes: [
    k(0, p("C", [0.05, 1.3, 0.24], UP_MED)),
    k(1, p("C", [0.05, 1.38, 0.2], [-40, -90, 0])),
  ] },
  { gloss: "WATER", duration: 0.7, keyframes: [
    k(0, p("W", add(LOC.chin, [0.02, 0, 0.04]), [0, -60, 0])),
    k(0.5, p("W", add(LOC.chin, [0.02, 0, 0]), [0, -60, 0])),
    k(1, p("W", add(LOC.chin, [0.02, 0, 0.04]), [0, -60, 0])),
  ] },
  { gloss: "HOME", duration: 0.9, keyframes: [
    k(0, p("flatO", LOC.mouth, [-30, 180, 0])),
    k(1, p("flatO", [0.1, 1.46, 0.15], [-30, 180, 0])),
  ] },
  { gloss: "SCHOOL", duration: 0.8, keyframes: [
    k(0, p("B", [0.07, 1.24, 0.3], MED_DOWN), p("B", [0.07, 1.16, 0.3], MED_UP)),
    k(0.25, p("B", [0.07, 1.18, 0.3], MED_DOWN), p("B", [0.07, 1.16, 0.3], MED_UP)),
    k(0.6, p("B", [0.07, 1.24, 0.3], MED_DOWN), p("B", [0.07, 1.16, 0.3], MED_UP)),
    k(1, p("B", [0.07, 1.18, 0.3], MED_DOWN), p("B", [0.07, 1.16, 0.3], MED_UP)),
  ] },
  { gloss: "FRIEND", duration: 1.0, keyframes: [
    k(0, p("X", [0.05, 1.24, 0.3], MED_DOWN), p("X", [0.05, 1.2, 0.3], MED_UP)),
    k(0.5, p("X", [0.05, 1.2, 0.3], MED_UP), p("X", [0.05, 1.24, 0.3], MED_DOWN)),
    k(1, p("X", [0.05, 1.2, 0.3], MED_UP), p("X", [0.05, 1.24, 0.3], MED_DOWN)),
  ] },
  { gloss: "FAMILY", duration: 1.1, keyframes: [
    both(0, "F", [0.05, 1.24, 0.32], UP_OUT),
    both(0.5, "F", [0.18, 1.22, 0.26], [0, 90, 0]),
    both(1, "F", [0.06, 1.2, 0.22], UP_IN),
  ] },
  { gloss: "GO", duration: 0.7, keyframes: [
    k(0, p("index", [0.1, 1.25, 0.22], UP_OUT)),
    k(1, p("index", [0.16, 1.2, 0.42], FWD_DOWN)),
  ] },
  { gloss: "COME", duration: 0.7, keyframes: [
    k(0, p("index", [0.14, 1.2, 0.42], FWD_UP)),
    k(1, p("index", [0.08, 1.28, 0.24], UP_IN)),
  ] },
  { gloss: "WANT", duration: 0.8, keyframes: [
    both(0, "claw", [0.16, 1.15, 0.4], FWD_UP),
    both(1, "claw", [0.14, 1.15, 0.26], FWD_UP),
  ] },
  { gloss: "UNDERSTAND", duration: 0.8, keyframes: [
    k(0, p("S", LOC.forehead, UP_IN)),
    k(0.4, p("S", LOC.forehead, UP_IN)),
    k(1, p("index", add(LOC.forehead, [0, 0.02, 0.02]), UP_IN)),
  ] },
  { gloss: "DEAF", duration: 0.8, keyframes: [
    k(0, p("index", LOC.ear, [0, 180, -30])),
    k(1, p("index", [0.04, 1.38, 0.18], UP_IN)),
  ] },
];

const library = new Map<string, SignClip>(SIGNS.map((s) => [s.gloss, s]));

export function getSign(gloss: string): SignClip | undefined {
  return library.get(gloss.toUpperCase());
}

/** Add or replace signs, e.g. clips exported from a motion-capture pipeline. */
export function registerSigns(clips: SignClip[]): void {
  for (const c of clips) library.set(c.gloss.toUpperCase(), c);
}

export function signGlosses(): string[] {
  return [...library.keys()].sort();
}

// ---- Fingerspelling ----

const LETTER_ROT: Record<string, Vec3> = {
  C: [0, -60, 0], O: [0, -60, 0], E: [0, -20, 0],
  G: [0, -20, 80], H: [0, -20, 80],
  P: [120, 0, 0], Q: [130, 0, 0],
};
const LETTER_SHAPE: Record<string, string> = { P: "K", Q: "G", J: "I", Z: "index" };

export function letterClip(letter: string, slide = 0): SignClip | undefined {
  const L = letter.toUpperCase();
  if (!/^[A-Z]$/.test(L)) return undefined;
  const shape = LETTER_SHAPE[L] ?? L;
  const at = add(LOC.fingerspell, [slide, 0, 0]);
  const rot = LETTER_ROT[L] ?? [0, -10, 0];
  if (L === "J") {
    return { gloss: L, duration: 0.7, keyframes: [
      k(0, p(shape, at, rot)),
      k(0.5, p(shape, add(at, [0, -0.06, 0]), rot)),
      k(1, p(shape, add(at, [-0.04, -0.05, 0]), [0, -70, 40])),
    ] };
  }
  if (L === "Z") {
    const pts: Vec3[] = [[-0.04, 0.04, 0], [0.04, 0.04, 0], [-0.04, -0.04, 0], [0.04, -0.04, 0]];
    return { gloss: L, duration: 0.8, keyframes: pts.map((d, i) => k(i / 3, p(shape, add(at, d), rot))) };
  }
  return { gloss: L, duration: 0.42, keyframes: [k(0, p(shape, at, rot)), k(1, p(shape, at, rot))] };
}

export function fingerspell(word: string): SignClip[] {
  const clips: SignClip[] = [];
  let prev = "";
  let slide = 0;
  for (const ch of word.toUpperCase()) {
    slide = ch === prev ? slide + 0.04 : 0; // repeated letters slide outward
    const clip = letterClip(ch, slide);
    if (clip) clips.push(clip);
    prev = ch;
  }
  return clips;
}
