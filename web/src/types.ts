/**
 * Sign data format. Signs are plain JSON so they can come from hand authoring,
 * motion capture, or pose estimation (e.g. MediaPipe on KSL videos).
 *
 * Coordinates are "signer space" in metres, mirrored per hand:
 *   x > 0 = outward toward that hand's own side, y = height above floor, z > 0 = forward (toward viewer).
 * `pos` is the wrist position (or the middle knuckle, see `HandPose.at`). `rot` is an XYZ Euler rotation in degrees; [0,0,0] means
 * fingers pointing up with the palm facing forward.
 */
export type Vec3 = [number, number, number];

/** 0 = straight, 1 = fully bent. One value for all joints, or [knuckle, middle, tip]. */
export type Curl = number | [number, number, number];

export interface Handshape {
  /** Thumb flexion across the palm (0 = alongside the index, 1 = tucked across). */
  thumb: number;
  /** Thumb abduction away from the hand (0 = against index, 1 = perpendicular). */
  thumbOut?: number;
  /** index, middle, ring, pinky */
  fingers: [Curl, Curl, Curl, Curl];
  /** Finger fanning; negative values cross index over middle. */
  spread?: number;
}

export interface HandPose {
  pos: Vec3;
  /**
   * Which part of the hand `pos` places: the wrist (default) or the middle finger's knuckle.
   * Signs captured from video use "knuckle", so the hand itself lands where the signer's hand was
   * whatever the avatar's hand size.
   */
  at?: "wrist" | "knuckle";
  rot?: Vec3;
  /** Name from the handshape library, or an inline handshape. */
  shape: string | Handshape;
}

export interface Keyframe {
  /** Normalised time within the clip, 0..1. */
  t: number;
  right?: HandPose;
  left?: HandPose;
}

export interface SignClip {
  gloss: string;
  /** Seconds at speed 1. */
  duration: number;
  keyframes: Keyframe[];
}
