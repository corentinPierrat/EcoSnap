import { test } from "node:test";
import assert from "node:assert/strict";

import { makePattern } from "../site/js/patterns.js";

const SIZE = 224;
const at = (image, y, x, c) => image[(y * SIZE + x) * 3 + c];

// Same assertions as test_patterns_follow_the_shared_definition in training/test_ecosnap_train.py.
test("patterns follow the shared definition", () => {
  const g = makePattern("gradient");
  assert.ok(g instanceof Float32Array);
  assert.equal(g.length, SIZE * SIZE * 3);
  assert.equal(at(g, 0, 223, 0), 255);
  assert.equal(at(g, 223, 0, 1), 255);
  assert.equal(at(g, 5, 7, 2), 128);
  const c = makePattern("checker");
  assert.equal(at(c, 0, 0, 0), 255);
  assert.equal(at(c, 0, 32, 0), 0);
  assert.equal(at(c, 32, 32, 1), 255);
  assert.ok(makePattern("gray").every((v) => v === 128));
  assert.throws(() => makePattern("noise"), /noise/);
});
