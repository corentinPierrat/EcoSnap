// EcoSnap: a photo in, its material and its Beijing bin out, computed on the device.
import { runBenchmark } from "./benchmark.js";
import { binFor, validateBins } from "./bins.js";
import { createClassifier } from "./classifier.js";
import { centerCropRect, rgbaToInput } from "./preprocess.js";
import { interpret } from "./results.js";

const SIZE = 224;
const BENCHMARK_RUNS = 20;
const ACCELERATOR_NAMES = { webgpu: "WebGPU", wasm: "CPU" };

const $ = (id) => document.getElementById(id);
const ui = {
  status: $("status"),
  photoInputs: [$("camera"), $("library")],
  frame: $("frame"),
  canvas: $("preview"),
  answer: $("answer"),
  label: $("label"),
  confidence: $("confidence"),
  bin: $("bin"),
  binZh: $("bin-zh"),
  binEn: $("bin-en"),
  tip: $("tip"),
  guess: $("guess"),
  timing: $("timing"),
  photoError: $("photo-error"),
  benchmark: $("benchmark"),
  benchmarkResult: $("benchmark-result"),
};
const context = ui.canvas.getContext("2d");
// A camera photo shrinks about 13 times to 224 px: the smoother filter keeps it close to the
// already downscaled TrashNet images the model learned from.
context.imageSmoothingQuality = "high";

let classifier;
let labels;
let bins;
let photo; // the last photo file read: each benchmark run decodes it again, like a new photo
let worksOffline = Boolean(navigator.serviceWorker?.controller); // a service worker serves this page from its cache
let picking = false; // the camera or the photo picker is open
let reloadPending = false; // a new publication is cached, the page still shows the previous one

const acceleratorName = () => ACCELERATOR_NAMES[classifier.accelerator] ?? classifier.accelerator;
const percent = (p) => `${Math.round(p * 100)}%`;
const ms = (value, digits = 0) => `${value.toFixed(digits)} ms`;
const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);

// state is loading, ready, busy or error; photo buttons only work when ready.
// Parts of the text joined by " · " each take their own line: the status tile is narrow.
function setState(state, text) {
  ui.status.dataset.state = state;
  const lines = document.createElement("span");
  for (const part of text.split(" · ")) {
    const line = document.createElement("span");
    line.className = "status-line";
    line.textContent = part;
    lines.append(line, " ");
  }
  ui.status.replaceChildren(lines);
  document.body.dataset.state = state;
  for (const input of ui.photoInputs) input.disabled = state !== "ready";
  ui.benchmark.disabled = state !== "ready" || !photo;
}

const setReady = () => setState("ready", `Ready (${acceleratorName()})${worksOffline ? " · Works offline" : ""}`);

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered HTTP ${response.status}`);
  return response.json();
}

async function start() {
  setState("loading", "Loading model…");
  try {
    [labels, bins] = await Promise.all([fetchJson("./model/labels.json"), fetchJson("./data/bins.json")]);
    validateBins(bins, labels);
    classifier = await createClassifier({ modelUrl: "./model/ecosnap.tflite" });
    setReady();
  } catch (error) {
    console.error(error);
    // The message and what to do in the wide tile of the stage, what the browser reported under it.
    const detail = document.createElement("small");
    detail.textContent = error.message;
    ui.photoError.textContent = "Could not load the model. Check the connection, then reload the page.";
    ui.photoError.append(detail);
    ui.photoError.hidden = false;
    setState("error", "Model not loaded");
  }
}

// A photo the browser cannot read, as opposed to a model that fails.
class PhotoError extends Error {}

// Decodes the photo upright: the EXIF orientation of phone photos is applied.
async function decode(file) {
  try {
    return await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch (error) {
    // An engine that does not know this option rejects it with a TypeError: retry without options.
    if (error instanceof TypeError) return createImageBitmap(file);
    throw error;
  }
}

// Photo to answer: decoding, then the centered square shrunk to 224 x 224 on the
// visible canvas (what is shown is what the model sees), then the model.
async function analyze(file) {
  try {
    const bitmap = await decode(file);
    try {
      const { sx, sy, size } = centerCropRect(bitmap.width, bitmap.height);
      context.drawImage(bitmap, sx, sy, size, size, 0, 0, SIZE, SIZE);
    } finally {
      bitmap.close(); // decoded, a 48 Mpx photo takes about 190 MB
    }
  } catch (error) {
    throw new PhotoError("Could not read this photo.", { cause: error });
  }
  return classifier.predict(rgbaToInput(context.getImageData(0, 0, SIZE, SIZE).data, SIZE));
}

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

// The stage re-tiles when the answer changes. Where the engine has view transitions, the photo
// glides to its corner. Elsewhere the change is immediate and the answer's tiles settle in again.
function retile(update) {
  if (document.startViewTransition && !reducedMotion.matches) {
    // A skipped transition (a hidden tab, for instance) has applied the update all the same.
    document.startViewTransition(update).ready.catch(() => {});
    return;
  }
  update();
  for (const animation of ui.answer.getAnimations({ subtree: true })) {
    animation.cancel();
    animation.play();
  }
}

function showResult(result, modelMs, totalMs) {
  const bin = result.unsure ? null : binFor(result.label, bins);
  const timing = `Inference: ${ms(modelMs)} (${acceleratorName()}) · Total: ${ms(totalMs)}`;
  retile(() => {
    ui.photoError.hidden = true;
    ui.frame.dataset.empty = "false";
    if (result.unsure) {
      ui.label.textContent = "Not sure";
      ui.confidence.textContent = "";
      ui.bin.hidden = true;
      ui.tip.textContent = "Try again closer, with one object in the frame.";
      ui.guess.textContent = `Best guess: ${capitalize(result.label)} ${percent(result.confidence)}`;
      ui.guess.hidden = false;
    } else {
      ui.label.textContent = capitalize(result.label);
      ui.confidence.textContent = percent(result.confidence);
      ui.bin.style.setProperty("--bin", bin.color);
      ui.binZh.textContent = bin.nameZh;
      ui.binEn.textContent = bin.nameEn;
      ui.bin.hidden = false;
      ui.tip.textContent = bin.tip;
      ui.guess.hidden = true;
    }
    ui.timing.textContent = timing;
    ui.answer.hidden = false;
  });
}

function showPhotoError() {
  retile(() => {
    ui.answer.hidden = true;
    ui.frame.dataset.empty = "true";
    ui.timing.textContent = ""; // it timed the previous photo
    ui.photoError.textContent = "Could not read this photo. Try another one.";
    ui.photoError.hidden = false;
  });
}

// The model failed even after moving to the CPU: no photo can be analyzed any more.
function failModel(error) {
  console.error(error);
  ui.answer.hidden = true;
  ui.timing.textContent = "";
  ui.photoError.textContent = "The model stopped working: reload the page or reopen the app.";
  ui.photoError.hidden = false;
  setState("error", "The model stopped working.");
}

async function onPhoto(event) {
  const file = event.target.files?.[0];
  event.target.value = ""; // so that picking the same photo again still counts as a change
  picking = false;
  if (!file) return;
  setState("busy", "Analyzing the photo…");
  ui.benchmarkResult.textContent = ""; // it measured the previous photo
  photo = undefined;
  try {
    const started = performance.now(); // total time: decoding, cropping and the model
    const { probs, modelMs } = await analyze(file);
    photo = file;
    showResult(interpret(probs, labels), modelMs, performance.now() - started);
  } catch (error) {
    if (!(error instanceof PhotoError)) return failModel(error);
    console.error(error);
    showPhotoError();
  }
  setReady();
}

async function onBenchmark() {
  setState("busy", `Benchmark: ${BENCHMARK_RUNS} runs…`);
  ui.benchmarkResult.textContent = "";
  const accelerator = acceleratorName();
  try {
    // Every run goes from the photo file to the answer, decoding included.
    const { model, total } = await runBenchmark(async () => {
      const started = performance.now();
      const { modelMs } = await analyze(photo);
      return { modelMs, totalMs: performance.now() - started };
    }, BENCHMARK_RUNS);
    ui.benchmarkResult.textContent =
      acceleratorName() === accelerator
        ? `Model: median ${ms(model.median, 1)} (min ${model.min.toFixed(1)}, max ${model.max.toFixed(1)}) · ` +
          `Total: median ${ms(total.median, 1)} · ${accelerator} · ${model.n} runs`
        : `${accelerator} failed during the benchmark and the ${acceleratorName()} took over: run it again.`;
  } catch (error) {
    if (!(error instanceof PhotoError)) return failModel(error);
    console.error(error);
    ui.benchmarkResult.textContent = `Benchmark failed: ${error.message}`;
  }
  setReady();
}

// Offline mode. The page gets a controller once the service worker has cached every file:
// from then on it works offline, and the status says so.
// New publication. A page that already had a controller and gets another one still shows the
// previous publication, while the new worker has just cached the new one: the page reloads.
function onControllerChange() {
  if (worksOffline) {
    reloadPending = true;
    // At once when no answer is on screen. An answer being read stays until the app comes back to the front.
    if (ui.answer.hidden) reloadIfSafe();
    return;
  }
  worksOffline = true;
  if (ui.status.dataset.state === "ready") setReady();
}

// Never under a photo being taken or analyzed: it would be lost.
function reloadIfSafe() {
  if (reloadPending && !picking && document.body.dataset.state !== "busy") location.reload();
}

// Registered once the model has loaded, so that a first visit downloads the model and the
// runtime before the service worker caches them.
async function registerServiceWorker() {
  if (!navigator.serviceWorker) return;
  try {
    const registration = await navigator.serviceWorker.register("./sw.js");
    // An app left open looks for a new publication each time it comes back to the front.
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState !== "visible") return;
      reloadIfSafe();
      registration.update().catch(() => {}); // offline: nothing to look for
    });
  } catch (error) {
    console.warn("Offline mode unavailable:", error);
  }
}

// No zoom: the screen is laid out to be read as it is. The viewport tag and CSS touch-action
// cover touch screens. A trackpad pinch arrives as Safari's gesture events, or elsewhere as a
// wheel event with the Control key. Keyboard zoom stays, for those who need larger text.
for (const type of ["gesturestart", "gesturechange"]) {
  document.addEventListener(type, (event) => event.preventDefault());
}
document.addEventListener("wheel", (event) => event.ctrlKey && event.preventDefault(), { passive: false });

for (const input of ui.photoInputs) {
  input.addEventListener("click", () => (picking = true));
  input.addEventListener("cancel", () => (picking = false));
  input.addEventListener("change", onPhoto);
}
ui.benchmark.addEventListener("click", onBenchmark);
navigator.serviceWorker?.addEventListener("controllerchange", onControllerChange);
start().then(registerServiceWorker);
