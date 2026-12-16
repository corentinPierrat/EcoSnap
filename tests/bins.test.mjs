import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { binInfo, validateBins } from "../site/js/bins.js";

const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];
const bins = JSON.parse(readFileSync(new URL("../site/data/bins.json", import.meta.url), "utf8"));
const page = readFileSync(new URL("../site/index.html", import.meta.url), "utf8");

test("bins.json covers every class", () => {
  validateBins(bins, CLASSES);
});

test("validateBins names every class without a bin", () => {
  const { trash, ...partial } = bins.classes;
  assert.throws(() => validateBins({ ...bins, classes: partial }, CLASSES), /trash/);
  const { glass, ...fewer } = partial;
  assert.throws(() => validateBins({ ...bins, classes: fewer }, CLASSES), /glass.*trash/);
});

test("validateBins rejects a class sent to an unknown bin", () => {
  const classes = { ...bins.classes, glass: { bin: "compost" } };
  assert.throws(() => validateBins({ ...bins, classes }, CLASSES), /compost.*glass/);
});

test("validateBins rejects a bin without the share that names it", () => {
  const { sureFrom, ...other } = bins.bins.other;
  assert.throws(() => validateBins({ ...bins, bins: { ...bins.bins, other } }, CLASSES), /other.*sureFrom/);
  assert.throws(() => validateBins({ ...bins, bins: { ...bins.bins, other: { ...other, sureFrom: 60 } } }, CLASSES), /sureFrom/);
});

test("binInfo gives the bin as Beijing names it", () => {
  assert.deepEqual(binInfo("other", bins), { key: "other", nameEn: "Other waste", nameZh: "其他垃圾", color: "#616161" });
  assert.equal(binInfo("recyclable", bins).nameZh, "可回收物");
  assert.throws(() => binInfo("compost", bins));
});

// The page shows the bins before bins.json has loaded: its copy must say the same thing.
test("the page's first paint shows the bins of bins.json", () => {
  const painted = [...page.matchAll(/<div class="share" data-bin="([^"]+)" style="--bin: ([^"]+)">\s*<span class="share-zh" lang="zh-CN">([^<]+)<\/span>\s*<span class="share-en">([^<]+)<\/span>/g)];
  assert.deepEqual(
    painted.map(([, key, color, nameZh, nameEn]) => ({ key, color, nameZh, nameEn })),
    Object.keys(bins.bins).map((key) => binInfo(key, bins)),
  );
});
