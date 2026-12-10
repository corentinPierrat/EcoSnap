// Runs the EcoSnap model with LiteRT.js: WebGPU first, then the CPU (wasm) when
// WebGPU is missing, fails, never answers or returns nonsense, at the start or later.

const INPUT_SHAPE = [1, 224, 224, 3];
// Past these, an accelerator counts as broken: WebGPU hands out a device in
// milliseconds, and a phone compiles and runs the model in a few seconds.
const LIMITS = { gpuMs: 5000, compileMs: 30000 };

// LiteRT.js throws if it is loaded twice, so the loading promise is kept per module object.
const runtimes = new WeakMap();

export async function createClassifier({
  modelUrl,
  accelerators = ["webgpu", "wasm"],
  wasmDir = "./vendor/litertjs/wasm/",
  lite,
  gpuHost = globalThis.navigator, // holds .gpu: probed first, hidden when WebGPU cannot be used
  limits = LIMITS,
} = {}) {
  // Downloaded once, outside the time limits: a slow network is not a broken accelerator.
  const modelBytes = await download(modelUrl);
  let lastError;
  if (accelerators.includes("webgpu")) {
    const problem = await webGpuProblem(gpuHost?.gpu, limits.gpuMs);
    if (problem) {
      // LiteRT.js asks navigator.gpu for a device while it loads, with no time limit.
      // Hidden, that request fails at once and LiteRT.js carries on without WebGPU.
      hideGpu(gpuHost);
      accelerators = accelerators.filter((accelerator) => accelerator !== "webgpu");
      lastError = new Error(problem);
    }
  }
  // Imported on demand, never statically, so that Node tests do not execute LiteRT.js.
  lite ??= await import("../vendor/litertjs/core.js");
  if (!runtimes.has(lite)) runtimes.set(lite, lite.loadLiteRt(wasmDir));
  await runtimes.get(lite);

  const engine = { lite, modelBytes, limits };
  for (const [index, accelerator] of accelerators.entries()) {
    try {
      return classifierFor(engine, await compile(engine, accelerator), accelerators.slice(index + 1));
    } catch (error) {
      lastError = error;
    }
  }
  throw new Error(`Model failed to load: ${lastError?.message ?? "no accelerator to try"}`);
}

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

// Null when the browser hands out a WebGPU device in time; otherwise, why not.
async function webGpuProblem(gpu, ms) {
  if (!gpu) return "this browser has no WebGPU";
  try {
    const adapter = await within(gpu.requestAdapter({ powerPreference: "high-performance" }), ms, "WebGPU did not answer");
    if (!adapter) return "WebGPU has no adapter";
    const device = await within(adapter.requestDevice(), ms, "WebGPU did not answer", (late) => late.destroy());
    device.destroy(); // LiteRT.js asks for its own
    return null;
  } catch (error) {
    return error.message;
  }
}

function hideGpu(host) {
  if (host && host.gpu !== undefined) Object.defineProperty(host, "gpu", { value: undefined, configurable: true });
}

// Compiles the model for one accelerator, then runs it once on a black image: the
// first photo does not pay for the preparation, and an accelerator that fails,
// never answers or returns nonsense shows up here.
function compile({ lite, modelBytes, limits }, accelerator) {
  const attempt = (async () => {
    const model = await lite.loadAndCompile(modelBytes, { accelerator });
    try {
      const { probs } = await run(lite, model, new Float32Array(224 * 224 * 3));
      if (!isDistribution(probs)) throw new Error(`${accelerator} returned values that are not probabilities`);
      // Without JSPI (Safari), LiteRT.js quietly compiles for wasm a model that WebGPU cannot run whole.
      return { model, accelerator: model.options?.accelerator ?? accelerator };
    } catch (error) {
      release(model);
      throw error;
    }
  })();
  const late = (compiled) => release(compiled.model);
  return within(attempt, limits.compileMs, `${accelerator} did not answer within ${limits.compileMs / 1000} s`, late);
}

// A softmax output: finite, non-negative values adding up to 1 (255/256 for the
// int8 model, whose output moves in steps of 1/256).
function isDistribution(probs) {
  let sum = 0;
  for (const p of probs) {
    if (!Number.isFinite(p) || p < 0) return false;
    sum += p;
  }
  return Math.abs(sum - 1) < 0.05;
}

function classifierFor(engine, compiled, fallbacks) {
  let current = compiled;
  return {
    get accelerator() {
      return current.accelerator;
    },
    async predict(input) {
      try {
        return await run(engine.lite, current.model, input);
      } catch (error) {
        // The accelerator broke after the start (a lost GPU device, for one): the
        // next one takes over, for this photo and the following ones.
        if (fallbacks.length === 0) throw error;
        console.warn(`${current.accelerator} failed, moving to ${fallbacks[0]}:`, error);
        release(current.model);
        current = await compile(engine, fallbacks.shift());
        return run(engine.lite, current.model, input);
      }
    },
    dispose() {
      release(current.model);
    },
  };
}

async function run(lite, model, input) {
  const tensor = new lite.Tensor(input, INPUT_SHAPE);
  let outputs = [];
  try {
    const start = performance.now();
    outputs = await model.run([tensor]);
    // data() copies a WebGPU tensor to the CPU itself, and returns a copy of the values.
    const probs = await outputs[0].data();
    return { probs, modelMs: performance.now() - start };
  } finally {
    tensor.delete();
    for (const output of outputs) output.delete();
  }
}

// A model on a lost GPU device may refuse to be freed: there is nothing more to do then.
function release(model) {
  try {
    model.delete();
  } catch (error) {
    console.warn("Could not free a model:", error);
  }
}

// Settles as `promise` does, or rejects with `message` after `ms`; a result that
// arrives later goes to `discard`, so that nothing is leaked.
function within(promise, ms, message, discard = () => {}) {
  let timer;
  const expiry = new Promise((resolve, reject) => {
    timer = setTimeout(() => {
      promise.then(discard, () => {});
      reject(new Error(message));
    }, ms);
  });
  return Promise.race([promise, expiry]).finally(() => clearTimeout(timer));
}
