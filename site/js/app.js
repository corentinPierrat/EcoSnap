// EcoSnap: a photo in, its Beijing bin out, computed on the device.
import { runBenchmark } from "./benchmark.js";
import { binInfo, validateBins } from "./bins.js";
import { createClassifier } from "./classifier.js";
import { centerCropRect, rgbaToInput } from "./preprocess.js";
import { interpret, percentages } from "./results.js";

const SIZE = 224;
const BENCHMARK_RUNS = 20;
const SLOW_AFTER_MS = 2500; // a load that lasts longer says how much is being downloaded
const ACCELERATOR_NAMES = { webgpu: "WebGPU", wasm: "CPU" };

const $ = (id) => document.getElementById(id);
const ui = {
  root: document.documentElement,
  themeColor: document.querySelector('meta[name="theme-color"]'),
  status: $("status"),
  photoInputs: [$("camera"), $("library")],
  frame: $("frame"),
  canvas: $("preview"),
  binZh: $("bin-zh"),
  binEn: $("bin-en"),
  problemText: $("problem-text"),
  problemDetail: $("problem-detail"),
  reload: $("reload"),
  split: $("split"),
  caption: $("caption"),
  announce: $("announce"),
  times: $("times"),
  timeModel: $("time-model"),
  timeTotal: $("time-total"),
  timeAccelerator: $("time-accelerator"),
  speedHint: $("speed-hint"),
  benchmark: $("benchmark"),
  benchmarkResult: $("benchmark-result"),
};
const PAPER = ui.themeColor.content; // the ground of the page while it has no bin to show
// willReadFrequently keeps the canvas in memory from the first photo. Without it, Chrome draws the
// first photos on the GPU, then moves the canvas to memory: the two do not shrink a photo to the
// same pixels, and the same photo got two slightly different answers.
const context = ui.canvas.getContext("2d", { willReadFrequently: true });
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
const ms = (value, digits = 0) => `${value.toFixed(digits)} ms`;

// state is loading, ready, busy or error; photo buttons only work when ready.
// Parts of the text joined by " · " each get their own line in the bar.
function setState(state, text) {
  ui.status.dataset.state = state;
  ui.status.replaceChildren(
    ...text.split(" · ").flatMap((part) => {
      const line = document.createElement("span");
      line.className = "status-line";
      line.textContent = part;
      return [line, " "];
    }),
  );
  document.body.dataset.state = state;
  for (const input of ui.photoInputs) input.disabled = state !== "ready";
  ui.benchmark.disabled = state !== "ready" || !photo;
}

const setReady = () => setState("ready", `Ready (${acceleratorName()})${worksOffline ? " · Works offline" : ""}`);

// The reading shows one block at a time: ask, result, unsure or problem.
const show = (view) => (document.body.dataset.view = view);
// An answer, sure or not, is something being read. A question or a problem is not.
const answerOnScreen = () => ["result", "unsure"].includes(document.body.dataset.view);

// The whole page takes the colour of the bin, the browser's own bar included. Without a colour, back to paper.
function setGround(color) {
  if (color) ui.root.style.setProperty("--ground", color);
  else ui.root.style.removeProperty("--ground");
  ui.root.toggleAttribute("data-drenched", Boolean(color));
  ui.themeColor.content = color ?? PAPER;
}

// The two bins of the page: a legend at rest, the model's shares once it has looked (see styles.css).
// points holds one whole percentage per bin of the answer.
function setSplit(mode, answer, points = []) {
  ui.split.dataset.mode = mode;
  for (const field of ui.split.children) {
    const index = answer ? answer.shares.findIndex(({ bin }) => bin === field.dataset.bin) : -1;
    field.style.setProperty("--share", index < 0 ? 1 : points[index]);
    field.toggleAttribute("data-chosen", mode === "bar" && answer.bin === field.dataset.bin);
    field.querySelector(".share-value").textContent = index < 0 ? "" : `${points[index]}%`;
  }
}

function showProblem(text, { detail = "", canReload = false } = {}) {
  setGround(null);
  setSplit("legend");
  show("problem");
  ui.problemText.textContent = text;
  ui.problemDetail.textContent = detail;
  ui.problemDetail.hidden = !detail;
  ui.reload.hidden = !canReload;
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered HTTP ${response.status}`);
  return response.json();
}

async function start() {
  setState("loading", "Loading model…");
  // Nothing cached yet: the model and its runtime are coming over the network, minutes on a slow link.
  const slow = worksOffline ? undefined : setTimeout(() => document.body.toggleAttribute("data-slow", true), SLOW_AFTER_MS);
  try {
    [labels, bins] = await Promise.all([fetchJson("./model/labels.json"), fetchJson("./data/bins.json")]);
    validateBins(bins, labels);
    classifier = await createClassifier({ modelUrl: "./model/ecosnap.tflite" });
    setReady();
  } catch (error) {
    console.error(error);
    showProblem("Could not load the model. Check the connection, then reload.", { detail: error.message, canReload: true });
    setState("error", "Model not loaded");
  } finally {
    clearTimeout(slow);
    document.body.removeAttribute("data-slow");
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

// The one moving part: the screen of the answer rises from the bottom over the blank one
// (the rise itself is in styles.css). Where the engine has no view transitions, or under
// reduced motion, the change is immediate.
function rise(update) {
  if (!document.startViewTransition || reducedMotion.matches) return update();
  // A skipped transition (a hidden tab, for instance) has applied the update all the same.
  document.startViewTransition(update).ready.catch(() => {});
}

// Back to the blank card, at once. Every answer then rises on paper, even the same bin twice in a row.
function clearReading() {
  setGround(null);
  setSplit("legend");
  show("ask");
  ui.announce.textContent = "";
}

function showTimes(modelMs, totalMs) {
  ui.timeModel.textContent = ms(modelMs);
  ui.timeTotal.textContent = ms(totalMs);
  ui.timeAccelerator.textContent = acceleratorName();
  ui.times.hidden = false;
  ui.speedHint.textContent = `Benchmark runs this photo ${BENCHMARK_RUNS} times.`;
}

function clearTimes() {
  ui.times.hidden = true;
  ui.speedHint.textContent = "Take a photo, then time the model on it.";
}

function showResult(answer, modelMs, totalMs) {
  const points = percentages(answer.shares.map(({ share }) => share));
  ui.frame.dataset.empty = "false";
  showTimes(modelMs, totalMs);
  if (answer.unsure) {
    // No colour takes the screen: each bin keeps its own, as wide as its share.
    setSplit("shares", answer, points);
    show("unsure");
    ui.announce.textContent = "Not sure. Try again closer, with one object in the frame.";
    return;
  }
  const bin = binInfo(answer.bin, bins);
  const sure = points[answer.shares.findIndex((entry) => entry.bin === answer.bin)];
  // One figure per part of the bar, in the bar's order: each reads under its own part.
  const figures = answer.shares.map((entry, index) => {
    const figure = document.createElement("span");
    if (entry.bin === answer.bin) {
      figure.className = "confidence";
      figure.textContent = `${sure}% sure`;
    } else if (points[index] > 0) {
      figure.textContent = `${points[index]}% ${binInfo(entry.bin, bins).nameEn}`;
    }
    return figure;
  });
  rise(() => {
    ui.binZh.textContent = bin.nameZh;
    ui.binEn.textContent = bin.nameEn;
    ui.caption.replaceChildren(...figures);
    setSplit("bar", answer, points);
    setGround(bin.color);
    show("result");
    ui.announce.textContent = `${bin.nameEn}. ${sure}% sure.`;
  });
}

function showPhotoError() {
  ui.frame.dataset.empty = "true";
  clearTimes(); // they timed the previous photo
  showProblem("Could not read this photo. Try another one.");
}

// The model failed even after moving to the CPU: no photo can be analyzed any more.
function failModel(error) {
  console.error(error);
  clearTimes();
  showProblem("The model stopped working. Reload the page, or reopen the app.", { canReload: true });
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
  clearReading();
  try {
    const started = performance.now(); // total time: decoding, cropping and the model
    const { probs, modelMs } = await analyze(file);
    photo = file;
    showResult(interpret(probs, labels, bins), modelMs, performance.now() - started);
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
        ? `${model.n} runs on ${accelerator}. Model: ${ms(model.median, 1)} median, ` +
          `${model.min.toFixed(1)} to ${model.max.toFixed(1)}. Total: ${ms(total.median, 1)} median.`
        : `${accelerator} failed during the benchmark and the ${acceleratorName()} took over. Run it again.`;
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
    if (!answerOnScreen()) reloadIfSafe();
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
ui.reload.addEventListener("click", () => location.reload());
navigator.serviceWorker?.addEventListener("controllerchange", onControllerChange);
start().then(registerServiceWorker);
