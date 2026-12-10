// Self-test: each model with each accelerator on synthetic images, compared with the
// probabilities the Python interpreter computed for the same images.
// Publishes window.__selftest = { done, pass, results } for tools/e2e.mjs.
import { createClassifier } from "./classifier.js";
import { makePattern } from "./patterns.js";

const MODELS = [
  { model: "int8", url: "./model/ecosnap.tflite" },
  { model: "dynamic", url: "./model/ecosnap_dynamic.tflite" },
];
const ACCELERATORS = ["webgpu", "wasm"];
const TOLERANCE = 0.03;
const TIMED_RUNS = 10;

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

async function check(model, url, accelerator, vectors) {
  let label = accelerator;
  const row = (pattern, fields) => ({ model, accelerator: label, pattern, maxAbsDiff: null, medianMs: null, ...fields });
  let classifier;
  try {
    classifier = await createClassifier({ modelUrl: url, accelerators: [accelerator] });
  } catch (error) {
    return vectors.patterns.map((pattern) => row(pattern, { ok: false, error: error.message }));
  }
  // LiteRT.js may compile for wasm a model that WebGPU cannot run whole: say where it really ran.
  if (classifier.accelerator !== accelerator) label = `${accelerator} (ran on ${classifier.accelerator})`;
  const rows = [];
  try {
    for (const pattern of vectors.patterns) {
      const input = makePattern(pattern);
      const expected = vectors[model][pattern];
      try {
        const { probs } = await classifier.predict(input);
        const maxAbsDiff = Math.max(...expected.map((p, i) => Math.abs(p - probs[i])));
        const times = [];
        for (let i = 0; i < TIMED_RUNS; i++) times.push((await classifier.predict(input)).modelMs);
        const ok = probs.length === expected.length && maxAbsDiff <= TOLERANCE;
        rows.push(row(pattern, { maxAbsDiff, medianMs: median(times), ok }));
      } catch (error) {
        rows.push(row(pattern, { ok: false, error: error.message }));
      }
    }
  } finally {
    classifier.dispose();
  }
  return rows;
}

async function run() {
  const response = await fetch("./model/selftest_vectors.json");
  if (!response.ok) throw new Error(`selftest_vectors.json: HTTP ${response.status}`);
  const vectors = await response.json();
  const results = [];
  for (const { model, url } of MODELS) {
    for (const accelerator of ACCELERATORS) {
      results.push(...(await check(model, url, accelerator, vectors)));
      render(results);
    }
  }
  // The app falls back to wasm, so int8 on wasm is what must work; WebGPU is reported only.
  const reference = results.filter((r) => r.model === "int8" && r.accelerator === "wasm");
  return { done: true, pass: reference.length > 0 && reference.every((r) => r.ok), results };
}

function render(results, outcome) {
  const format = (value, digits) => (typeof value === "number" ? value.toFixed(digits) : "-");
  document.getElementById("rows").replaceChildren(
    ...results.map((r) => {
      const tr = document.createElement("tr");
      const cells = [r.model, r.accelerator, r.pattern, format(r.maxAbsDiff, 4), `${format(r.medianMs, 1)} ms`];
      cells.push(r.ok ? "ok" : `failed${r.error ? `: ${r.error}` : ""}`);
      for (const text of cells) tr.append(Object.assign(document.createElement("td"), { textContent: text }));
      tr.lastChild.className = r.ok ? "ok" : "fail";
      return tr;
    }),
  );
  if (outcome) {
    const summary = document.getElementById("summary");
    summary.textContent = `${outcome.pass ? "PASS" : "FAIL"}${outcome.error ? `: ${outcome.error}` : ""}`;
    summary.className = outcome.pass ? "ok" : "fail";
  }
}

run()
  .catch((error) => ({ done: true, pass: false, results: [], error: error.message }))
  .then((outcome) => {
    window.__selftest = outcome;
    render(outcome.results, outcome);
  });
