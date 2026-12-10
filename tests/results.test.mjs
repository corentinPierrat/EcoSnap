import { test } from "node:test";
import assert from "node:assert/strict";

import { interpret } from "../site/js/results.js";

const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];

test("interpret picks the most likely class and the runner-up", () => {
  const r = interpret([0.1, 0.05, 0.05, 0.1, 0.65, 0.05], CLASSES);
  assert.equal(r.label, "plastic");
  assert.equal(r.confidence, 0.65);
  assert.equal(r.unsure, false);
  assert.deepEqual(r.runnerUp, { label: "cardboard", confidence: 0.1 });
});

test("interpret breaks ties in class order", () => {
  const r = interpret([0, 0.4, 0, 0.4, 0.2, 0], CLASSES);
  assert.equal(r.label, "glass");
  assert.equal(r.runnerUp.label, "paper");
});

test("interpret is unsure below 0.6 only", () => {
  assert.equal(interpret([0.59, 0.41, 0, 0, 0, 0], CLASSES).unsure, true);
  assert.equal(interpret([0.6, 0.4, 0, 0, 0, 0], CLASSES).unsure, false);
});

test("interpret rejects probabilities that do not match the labels", () => {
  assert.throws(() => interpret([1, 0], CLASSES));
});
