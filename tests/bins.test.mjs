import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { binFor, validateBins } from "../site/js/bins.js";

const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];
const bins = JSON.parse(readFileSync(new URL("../site/data/bins.json", import.meta.url), "utf8"));

test("bins.json covers every class", () => {
  validateBins(bins, CLASSES);
});

test("validateBins names every class without a bin", () => {
  const { trash, ...partial } = bins.classes;
  assert.throws(() => validateBins({ ...bins, classes: partial }, CLASSES), /trash/);
  const { glass, ...fewer } = partial;
  assert.throws(() => validateBins({ ...bins, classes: fewer }, CLASSES), /glass.*trash/);
});

test("binFor follows the Beijing rules", () => {
  assert.deepEqual(binFor("trash", bins), {
    bin: "other",
    nameEn: "Other waste",
    nameZh: "其他垃圾",
    color: "#616161",
    tip: "Not recyclable.",
  });
  assert.equal(binFor("glass", bins).nameZh, "可回收物");
});

test("binFor rejects an unknown class or bin", () => {
  assert.throws(() => binFor("banana", bins));
  assert.throws(() => binFor("glass", { ...bins, classes: { glass: { bin: "compost", tip: "" } } }), /compost/);
});
