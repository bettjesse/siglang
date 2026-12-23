import assert from "node:assert/strict";
import { test } from "node:test";
import { multiWordSigns, settledCount } from "../src/livechunk.ts";

const signs = multiWordSigns(["HELLO", "THANK-YOU", "YOU", "GOOD-MORNING-ALL"]);
const settled = (text: string) => settledCount(text.split(" "), signs);

test("multiWordSigns keeps only glosses made of several words", () => {
  assert.deepEqual(signs, [["thank", "you"], ["good", "morning", "all"]]);
});

test("a chunk never ends inside a multi-word sign", () => {
  assert.equal(settled("thank you"), 0); // "thank" alone would be signed, then "you" again
  assert.equal(settled("I want to Thank, you"), 3);
  assert.equal(settled("good morning all"), 0);
  assert.equal(settled("hello good morning x"), 1);
});

test("complete multi-word signs and ordinary words are released", () => {
  assert.equal(settled("thank you very"), 2);
  assert.equal(settled("hello my name"), 2);
  assert.equal(settled("hello"), 0);
  assert.equal(settledCount([], signs), 0);
});
