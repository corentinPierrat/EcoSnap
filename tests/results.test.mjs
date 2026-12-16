import { test } from "node:test";
import assert from "node:assert/strict";

import { interpret, percentages } from "../site/js/results.js";

const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];
const BINS = {
  bins: { recyclable: {}, other: {} },
  classes: {
    cardboard: { bin: "recyclable" },
    glass: { bin: "recyclable" },
    metal: { bin: "recyclable" },
    paper: { bin: "recyclable" },
    plastic: { bin: "recyclable" },
    trash: { bin: "other" },
  },
};

test("interpret adds up the materials of each bin", () => {
  const r = interpret([0.25, 0, 0, 0.5, 0, 0.25], CLASSES, BINS);
  assert.equal(r.bin, "recyclable");
  assert.equal(r.confidence, 0.75);
  assert.equal(r.unsure, false);
  assert.deepEqual(r.shares, [
    { bin: "recyclable", share: 0.75 },
    { bin: "other", share: 0.25 },
  ]);
});

test("interpret is sure of the bin when the model hesitates between two of its materials", () => {
  // No material reaches 0.6, the bin does.
  const r = interpret([0.5, 0, 0, 0.375, 0, 0.125], CLASSES, BINS);
  assert.equal(r.bin, "recyclable");
  assert.equal(r.unsure, false);
});

test("interpret follows the bin's share, not the most likely material", () => {
  // Trash is the most likely material, the recyclable ones add up to more.
  const r = interpret([0.125, 0.125, 0.125, 0.125, 0.125, 0.375], CLASSES, BINS);
  assert.equal(r.bin, "recyclable");
  assert.equal(r.confidence, 0.625);
});

test("interpret breaks ties in the order of bins.json", () => {
  assert.equal(interpret([0.5, 0, 0, 0, 0, 0.5], CLASSES, BINS).bin, "recyclable");
});

test("interpret is unsure below 0.6 only", () => {
  assert.equal(interpret([0.5, 0, 0, 0, 0, 0.5], CLASSES, BINS).unsure, true);
  assert.equal(interpret([0, 0, 0, 0, 0.375, 0.625], CLASSES, BINS).unsure, false);
  assert.equal(interpret([0.59, 0, 0, 0, 0, 0.41], CLASSES, BINS).unsure, true);
  assert.equal(interpret([0.6, 0, 0, 0, 0, 0.4], CLASSES, BINS).unsure, false);
});

test("interpret rejects probabilities that do not match the labels", () => {
  assert.throws(() => interpret([1, 0], CLASSES, BINS));
});

test("percentages are whole and add up to 100", () => {
  assert.deepEqual(percentages([0.96, 0.04]), [96, 4]);
  assert.deepEqual(percentages([0.555, 0.445]), [56, 44]);
  assert.deepEqual(percentages([1, 1, 1]), [34, 33, 33]);
  // int8 outputs do not always add up to exactly 1.
  assert.deepEqual(percentages([0.98, 0.0]), [100, 0]);
  assert.deepEqual(percentages([0, 0]), [0, 0]);
});
