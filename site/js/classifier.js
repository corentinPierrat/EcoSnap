// Runs the EcoSnap model with LiteRT.js: WebGPU first, then the CPU (wasm) if WebGPU fails.

const INPUT_SHAPE = [1, 224, 224, 3];

// LiteRT.js throws if it is loaded twice, so the loading promise is kept per module object.
const runtimes = new WeakMap();

export async function createClassifier({
  modelUrl,
  accelerators = ["webgpu", "wasm"],
  wasmDir = "./vendor/litertjs/wasm/",
  lite,
} = {}) {
  // Imported on demand, never statically, so that Node tests do not execute LiteRT.js.
  lite ??= await import("../vendor/litertjs/core.js");
  if (!runtimes.has(lite)) runtimes.set(lite, lite.loadLiteRt(wasmDir));
  await runtimes.get(lite);

  let lastError;
  for (const accelerator of accelerators) {
    let model;
    try {
      model = await lite.loadAndCompile(modelUrl, { accelerator });
      const classifier = wrap(lite, model, accelerator);
      // Warm-up: the first real photo does not pay for the preparation, and a broken accelerator shows up here.
      const { probs } = await classifier.predict(new Float32Array(224 * 224 * 3));
      if (!probs.every(Number.isFinite)) throw new Error(`${accelerator} returned non-finite values`);
      return classifier;
    } catch (error) {
      model?.delete();
      lastError = error;
    }
  }
  throw new Error(`Model failed to load: ${lastError?.message ?? "no accelerator to try"}`);
}

function wrap(lite, model, accelerator) {
  return {
    accelerator,
    async predict(input) {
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
    },
    dispose() {
      model.delete();
    },
  };
}
