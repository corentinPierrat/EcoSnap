import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";

import { createClassifier } from "../site/js/classifier.js";

const PROBS = [0.05, 0.1, 0.5, 0.2, 0.1, 0.05];
const MODEL_URL = "data:application/octet-stream;base64,AQID"; // the bytes 1, 2, 3
const FAST = { gpuMs: 20, compileMs: 20 }; // time limits short enough for tests
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const never = () => new Promise(() => {});

/** A navigator-like object whose WebGPU answers, refuses, or never answers. */
function host({ gpu = "works" } = {}) {
  const log = { devices: [] };
  const device = () => {
    const d = { destroyed: false, destroy() { this.destroyed = true; } };
    log.devices.push(d);
    return d;
  };
  const adapter = { requestDevice: async () => device() };
  const answers = {
    works: () => Promise.resolve(adapter),
    "no adapter": () => Promise.resolve(null),
    hangs: never,
  };
  return { log, gpu: gpu === "absent" ? undefined : { requestAdapter: answers[gpu] } };
}

/**
 * Stand-in for the LiteRT.js module. Per accelerator: `fail.compile` throws,
 * `hang.compile` never answers, `late.compile` answers after that many ms,
 * `fail.run` throws on every run, `fail.after` throws on runs after the
 * warm-up, `output` is what the model returns, and `compiledAs` is the
 * accelerator LiteRT.js really compiled for.
 */
function fakeLite({ fail = {}, hang = {}, late = {}, output = () => PROBS, compiledAs = (a) => a, gpuHost } = {}) {
  const log = { loadLiteRt: [], gpuAtLoad: [], models: [], runs: [], tensors: [] };
  class Tensor {
    constructor(values, shape) {
      this.values = values;
      this.shape = shape;
      this.deleted = false;
      log.tensors.push(this);
    }
    async data() {
      return this.values;
    }
    delete() {
      this.deleted = true;
    }
  }
  return {
    log,
    Tensor,
    async loadLiteRt(wasmDir) {
      log.loadLiteRt.push(wasmDir);
      log.gpuAtLoad.push(gpuHost?.gpu !== undefined);
    },
    async loadAndCompile(bytes, { accelerator }) {
      if (fail.compile?.includes(accelerator)) throw new Error(`${accelerator} cannot compile`);
      if (hang.compile?.includes(accelerator)) await never();
      if (late.compile?.[accelerator]) await sleep(late.compile[accelerator]);
      const model = {
        bytes,
        accelerator,
        options: { accelerator: compiledAs(accelerator) },
        deleted: false,
        runCount: 0,
        async run(inputs) {
          log.runs.push(inputs);
          this.runCount += 1;
          if (fail.run?.includes(accelerator)) throw new Error(`${accelerator} cannot run`);
          if (fail.after?.includes(accelerator) && this.runCount > 1) throw new Error(`${accelerator} device lost`);
          return [new Tensor(Float32Array.from(output(accelerator)), [1, 6])];
        },
        delete() {
          this.deleted = true;
        },
      };
      log.models.push(model);
      return model;
    },
  };
}

async function classifierWith({ gpu = "works", limits = FAST, accelerators, ...liteOptions } = {}) {
  const gpuHost = host({ gpu });
  const lite = fakeLite({ ...liteOptions, gpuHost });
  const classifier = await createClassifier({ modelUrl: MODEL_URL, lite, gpuHost, limits, accelerators });
  return { classifier, lite, gpuHost };
}

test("uses webgpu when it compiles and runs, from the downloaded model bytes", async () => {
  const { classifier, lite, gpuHost } = await classifierWith();
  assert.equal(classifier.accelerator, "webgpu");
  assert.deepEqual(
    lite.log.models.map((m) => [[...m.bytes], m.accelerator]),
    [[[1, 2, 3], "webgpu"]],
  );
  assert.equal(gpuHost.log.devices.every((d) => d.destroyed), true, "the probe device is released");
  classifier.dispose();
  assert.equal(lite.log.models[0].deleted, true);
});

test("falls back to wasm when webgpu compile throws", async () => {
  const { classifier } = await classifierWith({ fail: { compile: ["webgpu"] } });
  assert.equal(classifier.accelerator, "wasm");
});

test("falls back to wasm when the webgpu warm-up run throws", async () => {
  const { classifier, lite } = await classifierWith({ fail: { run: ["webgpu"] } });
  assert.equal(classifier.accelerator, "wasm");
  const [webgpu, wasm] = lite.log.models;
  assert.equal(webgpu.accelerator, "webgpu");
  assert.equal(webgpu.deleted, true);
  assert.equal(wasm.deleted, false);
});

test("falls back to wasm when the webgpu warm-up returns non-finite values", async () => {
  const { classifier, lite } = await classifierWith({
    output: (accelerator) => (accelerator === "webgpu" ? [NaN, 0, 0, 0, 0, 0] : PROBS),
  });
  assert.equal(classifier.accelerator, "wasm");
  assert.equal(lite.log.models[0].deleted, true);
});

test("falls back to wasm when the webgpu warm-up returns values that are not probabilities", async () => {
  const { classifier, lite } = await classifierWith({
    output: (accelerator) => (accelerator === "webgpu" ? [0, 0, 0, 0, 0, 0] : PROBS),
  });
  assert.equal(classifier.accelerator, "wasm");
  assert.equal(lite.log.models[0].deleted, true);
});

test("accepts the int8 output, which sums to 255/256", async () => {
  const int8 = [0, 0, 0, 255 / 256, 0, 0];
  const { classifier } = await classifierWith({ output: () => int8 });
  assert.equal(classifier.accelerator, "webgpu");
});

test("uses wasm without asking LiteRT.js for WebGPU when WebGPU never answers", async () => {
  const { classifier, lite, gpuHost } = await classifierWith({ gpu: "hangs" });
  assert.equal(classifier.accelerator, "wasm");
  assert.deepEqual(lite.log.gpuAtLoad, [false], "navigator.gpu is hidden before LiteRT.js loads");
  assert.equal(gpuHost.gpu, undefined);
  assert.deepEqual(lite.log.models.map((m) => m.accelerator), ["wasm"]);
});

test("uses wasm directly when the browser has no WebGPU adapter", async () => {
  for (const gpu of ["absent", "no adapter"]) {
    const { classifier, lite } = await classifierWith({ gpu });
    assert.equal(classifier.accelerator, "wasm", gpu);
    assert.deepEqual(lite.log.models.map((m) => m.accelerator), ["wasm"], gpu);
  }
});

test("falls back to wasm when the webgpu compile never answers", async () => {
  const { classifier } = await classifierWith({ hang: { compile: ["webgpu"] } });
  assert.equal(classifier.accelerator, "wasm");
});

test("frees a webgpu model that answers after the time limit", async () => {
  const { classifier, lite } = await classifierWith({ late: { compile: { webgpu: 60 } } });
  assert.equal(classifier.accelerator, "wasm");
  await sleep(120);
  const webgpu = lite.log.models.find((m) => m.accelerator === "webgpu");
  assert.ok(webgpu, "the late webgpu model arrived");
  assert.equal(webgpu.deleted, true);
});

test("rejects with a clear error when every accelerator fails", async () => {
  await assert.rejects(
    classifierWith({ fail: { compile: ["webgpu", "wasm"] } }),
    /Model failed to load: wasm cannot compile/,
  );
});

test("rejects with a clear error when WebGPU was the only choice and never answers", async () => {
  await assert.rejects(
    classifierWith({ gpu: "hangs", accelerators: ["webgpu"] }),
    /Model failed to load: WebGPU did not answer/,
  );
});

test("rejects when the model cannot be downloaded", async () => {
  const server = createServer((request, response) => response.writeHead(404).end());
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const url = `http://127.0.0.1:${server.address().port}/model/ecosnap.tflite`;
  try {
    await assert.rejects(
      createClassifier({ modelUrl: url, lite: fakeLite(), gpuHost: host(), limits: FAST }),
      /ecosnap\.tflite answered HTTP 404/,
    );
  } finally {
    server.close();
  }
});

test("reports the accelerator LiteRT.js really compiled for", async () => {
  // Without JSPI, LiteRT.js recompiles for wasm a model that WebGPU cannot run whole.
  const { classifier } = await classifierWith({ compiledAs: () => "wasm" });
  assert.equal(classifier.accelerator, "wasm");
});

test("moves to wasm and answers when the webgpu model fails after the start", async (t) => {
  const warn = t.mock.method(console, "warn", () => {});
  const { classifier, lite } = await classifierWith({ fail: { after: ["webgpu"] } });
  assert.equal(classifier.accelerator, "webgpu");
  const { probs } = await classifier.predict(new Float32Array(224 * 224 * 3));
  assert.deepEqual([...probs], [...Float32Array.from(PROBS)]);
  assert.equal(classifier.accelerator, "wasm");
  assert.equal(warn.mock.callCount(), 1, "the switch is logged");
  const [webgpu, wasm] = lite.log.models;
  assert.equal(webgpu.deleted, true);
  assert.equal(wasm.deleted, false);
});

test("rejects when the last accelerator fails after the start", async () => {
  const { classifier } = await classifierWith({ fail: { after: ["wasm"] }, accelerators: ["wasm"] });
  await assert.rejects(classifier.predict(new Float32Array(224 * 224 * 3)), /wasm device lost/);
});

test("predict returns 6 probabilities and a duration, and frees its tensors", async () => {
  const { classifier, lite } = await classifierWith();
  const input = new Float32Array(224 * 224 * 3).fill(7);
  const { probs, modelMs } = await classifier.predict(input);
  assert.equal(probs.length, 6);
  assert.deepEqual([...probs], [...Float32Array.from(PROBS)]);
  assert.ok(modelMs >= 0);
  const [inputTensor] = lite.log.runs.at(-1);
  assert.equal(inputTensor.values, input);
  assert.deepEqual(inputTensor.shape, [1, 224, 224, 3]);
  assert.ok(lite.log.tensors.every((t) => t.deleted), "every input and output tensor is freed");
});

test("loads the runtime only once for two classifiers", async () => {
  const gpuHost = host();
  const lite = fakeLite({ gpuHost });
  await createClassifier({ modelUrl: MODEL_URL, lite, gpuHost, limits: FAST });
  await createClassifier({ modelUrl: MODEL_URL, lite, gpuHost, limits: FAST, wasmDir: "./elsewhere/" });
  assert.deepEqual(lite.log.loadLiteRt, ["./vendor/litertjs/wasm/"]);
});
