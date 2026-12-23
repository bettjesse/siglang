import assert from "node:assert/strict";
import { test } from "node:test";
import { parseCapturedSigns } from "../src/capturedsigns.ts";

const pose = { pos: [0.1, 1.3, 0.2], rot: [0, 10, 0], shape: { thumb: 0.2, thumbOut: 0.5, spread: 0, fingers: [0, [0.1, 0.2, 0.3], 1, 1] } };

test("parseCapturedSigns keeps valid signs and drops broken ones whole", () => {
  const signs = parseCapturedSigns({
    signs: [
      { gloss: "WELCOME", duration: 1.2, keyframes: [{ t: 0, right: pose }, { t: 1, right: pose, left: { ...pose, shape: "B" } }] },
      { gloss: "NOPOS", duration: 1, keyframes: [{ t: 0, right: { shape: "B" } }] },
      { gloss: "ANCHORED", duration: 1, keyframes: [{ t: 0, right: { ...pose, at: "knuckle" } }] },
      { gloss: "BADANCHOR", duration: 1, keyframes: [{ t: 0, right: { ...pose, at: "elbow" } }] },
      { gloss: "BADFINGERS", duration: 1, keyframes: [{ t: 0, right: { ...pose, shape: { thumb: 0, fingers: [0, 0] } } }] },
      { gloss: "LATE", duration: 1, keyframes: [{ t: 1.5, right: pose }] },
      { gloss: "EMPTY", duration: 1, keyframes: [] },
      { gloss: "bad gloss!", duration: 1, keyframes: [{ t: 0, right: pose }] },
      null,
    ],
  });
  assert.deepEqual(signs.map((s) => s.gloss), ["WELCOME", "ANCHORED"]);
});

test("parseCapturedSigns tolerates files that are not sign data", () => {
  assert.deepEqual(parseCapturedSigns(null), []);
  assert.deepEqual(parseCapturedSigns({ signs: "nope" }), []);
  assert.deepEqual(parseCapturedSigns("<!doctype html>"), []);
});
