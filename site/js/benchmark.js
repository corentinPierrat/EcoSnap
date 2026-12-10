// Speed measurement: the numbers shown in the presentation.

export function summarize(times) {
  if (times.length === 0) throw new Error("No timings to summarize");
  const sorted = [...times].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  const median = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  return { n: sorted.length, median, min: sorted[0], max: sorted.at(-1) };
}

// Runs step() n times, one after the other (never in parallel), and summarizes both durations.
export async function runBenchmark(step, n = 20) {
  const model = [];
  const total = [];
  for (let i = 0; i < n; i++) {
    const { modelMs, totalMs } = await step();
    model.push(modelMs);
    total.push(totalMs);
  }
  return { model: summarize(model), total: summarize(total) };
}
