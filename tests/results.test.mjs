import { test } from "node:test";
import assert from "node:assert/strict";

import { interpret, percentages } from "../site/js/results.js";

const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];
const BINS = {
  bins: { recyclable: { sureFrom: 0.85 }, other: { sureFrom: 0.5 } },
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
  // The model hesitates between cardboard and paper: both go in the same bin.
  const r = interpret([0.5, 0, 0, 0.375, 0, 0.125], CLASSES, BINS);
  assert.equal(r.bin, "recyclable");
  assert.equal(r.confidence, 0.875);
  assert.equal(r.unsure, false);
  assert.deepEqual(r.shares, [
    { bin: "recyclable", share: 0.875 },
    { bin: "other", share: 0.125 },
  ]);
});

test("interpret names Recyclable from its own bar only", () => {
  assert.equal(interpret([0.85, 0, 0, 0, 0, 0.15], CLASSES, BINS).unsure, false);
  // Most of the answer is not enough: five materials out of six add up fast.
  const r = interpret([0.75, 0, 0, 0, 0, 0.25], CLASSES, BINS);
  assert.equal(r.unsure, true);
  assert.equal(r.bin, "recyclable");
  assert.equal(r.confidence, 0.75);
});

test("interpret names Other waste from its own bar only", () => {
  const half = interpret([0.5, 0, 0, 0, 0, 0.5], CLASSES, BINS);
  assert.equal(half.bin, "other");
  assert.equal(half.unsure, false);
  assert.equal(half.confidence, 0.5);
  const less = interpret([0.625, 0, 0, 0, 0, 0.375], CLASSES, BINS);
  assert.equal(less.unsure, true);
  assert.equal(less.bin, "recyclable");
});

test("interpret follows the bin's share, not the most likely material", () => {
  // Trash is the most likely material, yet its bin does not reach its bar, nor does the other one.
  const r = interpret([0.125, 0.125, 0.125, 0.125, 0.125, 0.375], CLASSES, BINS);
  assert.equal(r.unsure, true);
  assert.equal(r.bin, "recyclable");
  assert.equal(r.confidence, 0.625);
  // No material stands out, the bin does.
  assert.equal(interpret([0.1875, 0.1875, 0.1875, 0.1875, 0.1875, 0.0625], CLASSES, BINS).unsure, false);
});

test("interpret takes the largest share when several bins reach their bar", () => {
  const bins = { ...BINS, bins: { recyclable: { sureFrom: 0.25 }, other: { sureFrom: 0.25 } } };
  assert.equal(interpret([0.25, 0, 0, 0, 0, 0.75], CLASSES, bins).bin, "other");
  // On a tie, the bin that comes first in bins.json.
  assert.equal(interpret([0.5, 0, 0, 0, 0, 0.5], CLASSES, bins).bin, "recyclable");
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
