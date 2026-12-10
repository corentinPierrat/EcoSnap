import { test } from "node:test";
import assert from "node:assert/strict";

import { centerCropRect, rgbaToInput } from "../site/js/preprocess.js";

test("centerCropRect keeps the centered square", () => {
  assert.deepEqual(centerCropRect(512, 384), { sx: 64, sy: 0, size: 384 });
  assert.deepEqual(centerCropRect(3000, 4000), { sx: 0, sy: 500, size: 3000 });
  assert.deepEqual(centerCropRect(224, 224), { sx: 0, sy: 0, size: 224 });
  assert.deepEqual(centerCropRect(5, 2), { sx: 1, sy: 0, size: 2 }, "rounds down like the training code");
});

test("rgbaToInput keeps RGB in order and drops alpha", () => {
  const rgba = new Uint8ClampedArray([10, 20, 30, 255, 40, 50, 60, 0, 70, 80, 90, 255, 100, 110, 120, 255]);
  const input = rgbaToInput(rgba, 2);
  assert.ok(input instanceof Float32Array);
  assert.deepEqual([...input], [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
});

test("rgbaToInput rejects a buffer of the wrong size", () => {
  assert.throws(() => rgbaToInput(new Uint8ClampedArray(12), 2));
});
