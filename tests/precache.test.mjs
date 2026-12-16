import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const SITE = fileURLToPath(new URL("../site/", import.meta.url));
// Never needed offline: the service worker itself, the self-test page with its
// data, and the notes that come with the runtime and with the fonts.
const NOT_CACHED = [
  "sw.js",
  "fonts/OFL.txt",
  "selftest.html",
  "js/selftest.js",
  "js/patterns.js",
  "model/ecosnap_dynamic.tflite",
  "model/selftest_vectors.json",
  "vendor/litertjs/VERSION.txt",
  "vendor/litertjs/LICENSE",
];

const source = readFileSync(path.join(SITE, "sw.js"), "utf8");
const precache = JSON.parse(source.match(/const PRECACHE = (\[[\s\S]*?\]);/)[1]);

function siteFiles() {
  return readdirSync(SITE, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile() && !entry.name.startsWith("."))
    .map((entry) => path.relative(SITE, path.join(entry.parentPath, entry.name)).split(path.sep).join("/"))
    .sort();
}

test("every precached path exists", () => {
  assert.ok(precache.includes("./"), "the start URL is cached");
  assert.equal(new Set(precache).size, precache.length, "no duplicates: cache.addAll rejects them");
  for (const entry of precache) {
    assert.match(entry, /^\.\//, `${entry} is relative`);
    const file = entry === "./" ? "index.html" : entry.slice(2);
    assert.ok(existsSync(path.join(SITE, file)), `${entry} exists in site/`);
  }
});

test("every app file is precached", () => {
  const missing = siteFiles().filter((file) => !NOT_CACHED.includes(file) && !precache.includes(`./${file}`));
  assert.deepEqual(missing, [], "files the app would miss offline");
  const extra = NOT_CACHED.filter((file) => precache.includes(`./${file}`));
  assert.deepEqual(extra, [], "files that should stay out of the cache");
});

test("cache name is versioned", () => {
  assert.match(source, /^const CACHE = "ecosnap-v\d+";/);
});
