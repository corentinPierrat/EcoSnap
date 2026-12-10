import { test } from "node:test";
import assert from "node:assert/strict";

import { createClassifier } from "../site/js/classifier.js";

const PROBS = [0.05, 0.1, 0.5, 0.2, 0.1, 0.05];

/**
 * Stand-in for the LiteRT.js module. `fail.compile` and `fail.run` list the
 * accelerators whose loadAndCompile or run throws; `output(accelerator)` is
 * what a model compiled for that accelerator returns.
 */
function fakeLite({ fail = {}, output = () => PROBS } = {}) {
  const log = { loadLiteRt: [], models: [], runs: [], tensors: [] };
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
    },
    async loadAndCompile(modelUrl, { accelerator }) {
      if (fail.compile?.includes(accelerator)) throw new Error(`${accelerator} cannot compile`);
      const model = {
        modelUrl,
        accelerator,
        deleted: false,
        async run(inputs) {
          log.runs.push(inputs);
          if (fail.run?.includes(accelerator)) throw new Error(`${accelerator} cannot run`);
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

test("uses webgpu when it compiles and runs", async () => {
  const lite = fakeLite();
  const classifier = await createClassifier({ modelUrl: "./model/m.tflite", lite });
  assert.equal(classifier.accelerator, "webgpu");
  assert.deepEqual(
    lite.log.models.map((m) => [m.modelUrl, m.accelerator]),
    [["./model/m.tflite", "webgpu"]],
  );
  classifier.dispose();
  assert.equal(lite.log.models[0].deleted, true);
});

test("falls back to wasm when webgpu compile throws", async () => {
  const lite = fakeLite({ fail: { compile: ["webgpu"] } });
  const classifier = await createClassifier({ modelUrl: "m.tflite", lite });
  assert.equal(classifier.accelerator, "wasm");
});

test("falls back to wasm when the webgpu warm-up run throws", async () => {
  const lite = fakeLite({ fail: { run: ["webgpu"] } });
  const classifier = await createClassifier({ modelUrl: "m.tflite", lite });
  assert.equal(classifier.accelerator, "wasm");
  const [webgpu, wasm] = lite.log.models;
  assert.equal(webgpu.accelerator, "webgpu");
  assert.equal(webgpu.deleted, true);
  assert.equal(wasm.deleted, false);
});

test("falls back to wasm when the webgpu warm-up returns non-finite values", async () => {
  const lite = fakeLite({ output: (accelerator) => (accelerator === "webgpu" ? [NaN, 0, 0, 0, 0, 0] : PROBS) });
  const classifier = await createClassifier({ modelUrl: "m.tflite", lite });
  assert.equal(classifier.accelerator, "wasm");
  assert.equal(lite.log.models[0].deleted, true);
});

test("rejects with a clear error when every accelerator fails", async () => {
  const lite = fakeLite({ fail: { compile: ["webgpu", "wasm"] } });
  await assert.rejects(createClassifier({ modelUrl: "m.tflite", lite }), /Model failed to load: wasm cannot compile/);
});

test("predict returns 6 probabilities and a duration", async () => {
  const lite = fakeLite();
  const classifier = await createClassifier({ modelUrl: "m.tflite", lite });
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
  const lite = fakeLite();
  await createClassifier({ modelUrl: "a.tflite", lite });
  await createClassifier({ modelUrl: "b.tflite", lite, wasmDir: "./elsewhere/" });
  assert.deepEqual(lite.log.loadLiteRt, ["./vendor/litertjs/wasm/"]);
});
