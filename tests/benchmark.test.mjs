import { test } from "node:test";
import assert from "node:assert/strict";

import { runBenchmark, summarize } from "../site/js/benchmark.js";

test("summarize gives the median, min and max", () => {
  const times = [5, 1, 3];
  assert.deepEqual(summarize(times), { n: 3, median: 3, min: 1, max: 5 });
  assert.deepEqual(times, [5, 1, 3], "the caller's array is left as is");
  assert.equal(summarize([4, 1, 3, 2]).median, 2.5);
});

test("summarize rejects an empty list", () => {
  assert.throws(() => summarize([]));
});

test("runBenchmark calls the step n times, one after the other", async () => {
  let calls = 0;
  let running = 0;
  let maxRunning = 0;
  const step = async () => {
    const i = calls++;
    running++;
    maxRunning = Math.max(maxRunning, running);
    await new Promise((resolve) => setTimeout(resolve, 1));
    running--;
    return { modelMs: i, totalMs: 2 * i };
  };
  const result = await runBenchmark(step, 4);
  assert.equal(calls, 4);
  assert.equal(maxRunning, 1);
  assert.equal(result.model.median, 1.5);
  assert.equal(result.total.max, 6);
  assert.equal(result.total.n, 4);
});
