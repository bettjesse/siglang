import type { Curl, Handshape, HandPose, Keyframe, SignClip, Vec3 } from "./types.ts";

/**
 * Avatar signs captured from signer videos by tools/extract_avatar_signs.py
 * (web/public/avatar-signs.json). Invalid signs are dropped whole rather than half-played.
 */

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const vec3 = (v: unknown): v is Vec3 => Array.isArray(v) && v.length === 3 && v.every(num);
const curl = (v: unknown): v is Curl => num(v) || vec3(v);

function handshape(v: unknown): v is string | Handshape {
  if (typeof v === "string") return true;
  if (!v || typeof v !== "object") return false;
  const h = v as Partial<Handshape>;
  return (
    num(h.thumb) &&
    (h.thumbOut === undefined || num(h.thumbOut)) &&
    (h.spread === undefined || num(h.spread)) &&
    Array.isArray(h.fingers) &&
    h.fingers.length === 4 &&
    h.fingers.every(curl)
  );
}

function handPose(v: unknown): v is HandPose {
  if (!v || typeof v !== "object") return false;
  const p = v as Partial<HandPose>;
  return (
    vec3(p.pos) &&
    (p.at === undefined || p.at === "wrist" || p.at === "knuckle") &&
    (p.rot === undefined || vec3(p.rot)) &&
    handshape(p.shape)
  );
}

function keyframe(v: unknown): v is Keyframe {
  if (!v || typeof v !== "object") return false;
  const k = v as Partial<Keyframe>;
  return (
    num(k.t) && k.t >= 0 && k.t <= 1 &&
    (k.right === undefined || handPose(k.right)) &&
    (k.left === undefined || handPose(k.left))
  );
}

export function parseCapturedSigns(data: unknown): SignClip[] {
  const signs = (data as { signs?: unknown } | null)?.signs;
  if (!Array.isArray(signs)) return [];
  return signs.filter((s): s is SignClip => {
    const c = s as Partial<SignClip> | null;
    return (
      !!c &&
      typeof c.gloss === "string" &&
      /^[A-Z0-9-]+$/i.test(c.gloss) &&
      num(c.duration) &&
      c.duration > 0 &&
      Array.isArray(c.keyframes) &&
      c.keyframes.length > 0 &&
      c.keyframes.every(keyframe)
    );
  });
}
