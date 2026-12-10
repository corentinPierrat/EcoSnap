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
let photo; // the last photo read, kept for the benchmark

const acceleratorName = () => ACCELERATOR_NAMES[classifier.accelerator] ?? classifier.accelerator;
const percent = (p) => `${Math.round(p * 100)}%`;
const ms = (value, digits = 0) => `${value.toFixed(digits)} ms`;
const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);

// state is loading, ready, busy or error; photo buttons only work when ready.
function setState(state, text) {
  ui.status.dataset.state = state;
  ui.status.textContent = text;
  document.body.dataset.state = state;
  for (const input of ui.photoInputs) input.disabled = state !== "ready";
  ui.benchmark.disabled = state !== "ready" || !photo;
}

const setReady = () => setState("ready", `Ready (${acceleratorName()})`);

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
    setState("error", `Could not load the model: ${error.message}`);
  }
}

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

// Centered square, shrunk to 224 x 224 on the visible canvas: what is shown is what the model sees.
function classify(source) {
  const { sx, sy, size } = centerCropRect(source.width, source.height);
  context.drawImage(source, sx, sy, size, size, 0, 0, SIZE, SIZE);
  const input = rgbaToInput(context.getImageData(0, 0, SIZE, SIZE).data, SIZE);
  return classifier.predict(input);
}

function forgetPhoto() {
  photo?.close();
  photo = undefined;
}

function replay(element) {
  for (const animation of element.getAnimations()) {
    animation.cancel();
    animation.play();
  }
}

function showResult(result, modelMs, totalMs) {
  ui.photoError.hidden = true;
  ui.frame.dataset.empty = "false";
  if (result.unsure) {
    ui.label.textContent = "Not sure";
    ui.confidence.textContent = "";
    ui.bin.hidden = true;
    ui.tip.textContent = "Try again on a plain background.";
    ui.guess.textContent = `Best guess: ${capitalize(result.label)} ${percent(result.confidence)}`;
    ui.guess.hidden = false;
  } else {
    const bin = binFor(result.label, bins);
    ui.label.textContent = capitalize(result.label);
    ui.confidence.textContent = percent(result.confidence);
    ui.bin.style.setProperty("--bin", bin.color);
    ui.binZh.textContent = bin.nameZh;
    ui.binEn.textContent = bin.nameEn;
    ui.bin.hidden = false;
    ui.tip.textContent = bin.tip;
    ui.guess.hidden = true;
  }
  ui.timing.textContent = `Inference: ${ms(modelMs)} (${acceleratorName()}) · Total: ${ms(totalMs)}`;
  ui.answer.hidden = false;
  replay(ui.answer);
}

function showPhotoError() {
  ui.answer.hidden = true;
  ui.frame.dataset.empty = "true";
  ui.photoError.hidden = false;
}

async function onPhoto(event) {
  const file = event.target.files?.[0];
  event.target.value = ""; // so that picking the same photo again still counts as a change
  if (!file) return;
  setState("busy", "Analyzing the photo…");
  ui.benchmarkResult.textContent = ""; // it measured the previous photo
  try {
    const started = performance.now(); // total time: decoding, cropping and the model
    const decoded = await decode(file);
    forgetPhoto();
    photo = decoded;
    const { probs, modelMs } = await classify(photo);
    showResult(interpret(probs, labels), modelMs, performance.now() - started);
  } catch (error) {
    console.error(error);
    forgetPhoto();
    showPhotoError();
  } finally {
    setReady();
  }
}

async function onBenchmark() {
  setState("busy", `Benchmark: ${BENCHMARK_RUNS} runs…`);
  ui.benchmarkResult.textContent = "";
  try {
    const { model, total } = await runBenchmark(async () => {
      const started = performance.now();
      const { modelMs } = await classify(photo);
      return { modelMs, totalMs: performance.now() - started };
    }, BENCHMARK_RUNS);
    ui.benchmarkResult.textContent =
      `Model: median ${ms(model.median, 1)} (min ${model.min.toFixed(1)}, max ${model.max.toFixed(1)}) · ` +
      `Total: median ${ms(total.median, 1)} · ${acceleratorName()} · ${model.n} runs`;
  } catch (error) {
    console.error(error);
    ui.benchmarkResult.textContent = `Benchmark failed: ${error.message}`;
  } finally {
    setReady();
  }
}

// Offline mode. Registered once the model has loaded, so that a first visit
// downloads the model and the runtime before the service worker caches them.
function registerServiceWorker() {
  if (!("serviceWorker" in navigator)) return;
  navigator.serviceWorker.register("./sw.js").catch((error) => console.warn("Offline mode unavailable:", error));
}

for (const input of ui.photoInputs) input.addEventListener("change", onPhoto);
ui.benchmark.addEventListener("click", onBenchmark);
start().then(registerServiceWorker);
