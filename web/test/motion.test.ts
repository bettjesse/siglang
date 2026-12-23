import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three";
import { BodyProfile, closestSegments, separation } from "../src/collide.ts";
import { registerSigns } from "../src/lexicon.ts";
import { buildTimeline, REST, sample, type Frame, type Timeline } from "../src/timeline.ts";
import type { Vec3 } from "../src/types.ts";
import { sidewaysToModel } from "../src/vrmAvatar.ts";

const v = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

test("separation pushes crossing hands apart to exactly the minimum distance", () => {
  const a = { from: v(-0.1, 1.2, 0.3), to: v(0.1, 1.2, 0.3) };
  const b = { from: v(0, 1.1, 0.29), to: v(0, 1.3, 0.31) };
  const push = separation(a, b, 0.032);
  const moved = (s: typeof a, d: THREE.Vector3) => ({ from: s.from.clone().add(d), to: s.to.clone().add(d) });
  const after = moved(b, push);
  const before = moved(a, push.clone().negate());
  const { dist } = closestSegments(before.from, before.to, after.from, after.to);
  assert.ok(Math.abs(dist - 0.032) < 1e-6, `distance ${dist}`);
  assert.equal(separation(a, { from: v(0, 1.5, 0.3), to: v(0, 1.6, 0.3) }, 0.032).length(), 0);
});

test("separation lifts the second of two hands lying along the same line", () => {
  // Both hands pointing at each other at the same height (fingers overlapping).
  const left = { from: v(0.04, 1.2, 0.3), to: v(-0.1, 1.2, 0.3) };
  const right = { from: v(-0.04, 1.2, 0.3), to: v(0.1, 1.2, 0.3) };
  const push = separation(left, right, 0.032);
  assert.ok(push.y > 0.015 && Math.abs(push.x) < 1e-9 && Math.abs(push.z) < 1e-9, `push ${push.toArray()}`);
});

test("body profile reports how far a point is inside the front of the body", () => {
  const pts: THREE.Vector3[] = [];
  for (let x = -0.1; x <= 0.1001; x += 0.01) {
    for (let y = 1.0; y <= 1.4001; y += 0.01) pts.push(v(x, y, -0.1), v(x, y, 0.1));
  }
  const body = new BodyProfile(pts);
  assert.ok(Math.abs(body.depth(v(0, 1.2, 0.04)) - 0.06) < 1e-6);
  assert.equal(body.depth(v(0, 1.2, 0.15)), 0, "in front");
  assert.equal(body.depth(v(0, 1.2, -0.15)), 0, "behind");
  assert.equal(body.depth(v(0.4, 1.2, 0)), 0, "beside");
  // Moving sideways out of the body, the push fades out rather than dropping off a cliff.
  let prev = body.depth(v(0.09, 1.2, 0));
  for (let x = 0.092; x <= 0.14; x += 0.002) {
    const d = body.depth(v(x, 1.2, 0));
    assert.ok(Math.abs(d - prev) < 0.015, `jump of ${prev - d} at x=${x}`);
    prev = d;
  }
  assert.equal(prev, 0);
});

const frameAt = (time: number, right: Vec3): Frame => ({ time, right: { ...REST, pos: right }, left: REST });
const speedAt = (tl: Timeline, t: number) => {
  const a = sample(tl, t - 1e-3).right.pos;
  const b = sample(tl, t + 1e-3).right.pos;
  return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / 2e-3;
};

test("hands flow through keyframes on a continuing path but stop where they turn back", () => {
  const onward: Timeline = { frames: [frameAt(0, [0, 1, 0]), frameAt(1, [0.1, 1, 0]), frameAt(2, [0.2, 1, 0])], segments: [], duration: 2 };
  assert.deepEqual(sample(onward, 1).right.pos, [0.1, 1, 0]);
  assert.ok(speedAt(onward, 1) > 0.05, "keeps moving through the middle keyframe");

  const tap: Timeline = { frames: [frameAt(0, [0, 1, 0]), frameAt(1, [0.1, 1, 0]), frameAt(2, [0, 1, 0])], segments: [], duration: 2 };
  assert.ok(speedAt(tap, 1) < 1e-3, "pauses at the turning point");
});

test("a one-handed sign swings the moving hand forward from rest and leaves the other hand alone", () => {
  const tl = buildTimeline(["YOU"]);
  const first = tl.segments[0].start;
  const mid = sample(tl, first / 2);
  const start = sample(tl, first).right.pos;
  assert.ok(mid.right.pos[2] > Math.max(REST.pos[2], start[2]), "swings out in front of the body");
  for (let t = 0; t <= tl.duration; t += 0.05) {
    sample(tl, t).left.pos.forEach((c, i) => assert.ok(Math.abs(c - REST.pos[i]) < 1e-9, `left hand moved at t=${t}`));
  }
});

test("captured signs place the knuckle and blend steadily between their close keyframes", () => {
  const hand = (x: number, curl: number) => ({
    pos: [x, 1.3, 0.2] as Vec3,
    at: "knuckle" as const,
    shape: { thumb: 0, fingers: [curl, curl, curl, curl] as [number, number, number, number] },
  });
  registerSigns([
    { gloss: "CAPTURED-TEST", duration: 0.2, keyframes: [{ t: 0, right: hand(0, 0) }, { t: 0.5, right: hand(0.1, 1) }, { t: 1, right: hand(0.2, 0) }] },
  ]);
  const tl = buildTimeline(["CAPTURED-TEST"]);
  const { start } = tl.segments[0];
  assert.equal(sample(tl, start + 0.05).right.knuckle, 1);
  assert.equal(sample(tl, 0).right.knuckle, 0, "rest places the wrist");
  const blending = sample(tl, start / 2).right.knuckle ?? 0;
  assert.ok(blending > 0 && blending < 1, `blends on the way in: ${blending}`);
  // A quarter of the way between keyframes 0.1 s apart the fingers are a quarter curled: no easing to a stop.
  assert.ok(Math.abs(sample(tl, start + 0.025).right.shape.fingers[0][0] - 0.25) < 1e-6);
});

test("hands by the head take longer to reach and leave, and don't swing out in front on the way", () => {
  const high = { pos: [0.2, 1.65, 0.3] as Vec3, shape: "B" };
  registerSigns([{ gloss: "HIGH-TEST", duration: 0.4, keyframes: [{ t: 0, right: high }, { t: 1, right: high }] }]);
  const far = buildTimeline(["HIGH-TEST"]);
  const near = buildTimeline(["YOU"]);
  const leadOut = (tl: Timeline) => tl.duration - tl.segments[0].end;
  assert.ok(far.segments[0].start > near.segments[0].start + 0.15, `lead-in ${far.segments[0].start} vs ${near.segments[0].start}`);
  assert.ok(leadOut(far) > leadOut(near) + 0.1, `lead-out ${leadOut(far)} vs ${leadOut(near)}`);
  for (let t = 0; t <= far.duration; t += 0.02) {
    assert.ok(sample(far, t).right.pos[2] <= 0.3 + 1e-9, `swung forward to ${sample(far, t).right.pos[2]} at t=${t}`);
  }
});

test("near the head, sideways positions follow the model's head, not its shoulders", () => {
  const xScale = 0.8; // narrow shoulders
  const headHalf = 0.11; // wide head
  // Beside the body: shoulder widths.
  assert.ok(Math.abs(sidewaysToModel(0.15, 1.2, xScale, headHalf) - 0.12) < 1e-9);
  // At eye height: on the ear, then 5 cm outside it.
  assert.ok(Math.abs(sidewaysToModel(0.1, 1.67, xScale, headHalf) - 0.11) < 1e-9);
  assert.ok(Math.abs(sidewaysToModel(-0.15, 1.67, xScale, headHalf) + (0.11 + 0.05 * 0.8)) < 1e-9);
  assert.equal(sidewaysToModel(0, 1.67, xScale, headHalf), 0);
  // Between shoulders and chin the two measures blend, with no jump.
  const mid = sidewaysToModel(0.1, 1.475, xScale, headHalf);
  assert.ok(Math.abs(mid - (0.08 + 0.11) / 2) < 1e-9, `blend ${mid}`);
});
