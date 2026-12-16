// Turns the model's probabilities into an answer: a bin, not a material.
// The model gives one probability per material. A bin's share is the sum over the materials
// that go in it, so a photo the model reads as paper or as cardboard is still a sure "Recyclable".

// Below this share the app says "Not sure" instead of naming a bin.
export const UNSURE_THRESHOLD = 0.6;

export function interpret(probs, labels, bins, threshold = UNSURE_THRESHOLD) {
  if (probs.length !== labels.length) {
    throw new Error(`Got ${probs.length} probabilities for ${labels.length} labels`);
  }
  const shares = Object.keys(bins.bins).map((bin) => ({ bin, share: 0 }));
  labels.forEach((label, index) => {
    shares.find((entry) => entry.bin === bins.classes[label].bin).share += probs[index];
  });
  // The largest share wins; on a tie, the bin that comes first in bins.json.
  const best = shares.reduce((winner, entry) => (entry.share > winner.share ? entry : winner));
  return { bin: best.bin, confidence: best.share, unsure: best.share < threshold, shares };
}

// Whole percentages that add up to 100: each value rounded down, then the points left over go
// to the largest remainders (on a tie, to the first).
export function percentages(values) {
  const total = values.reduce((sum, value) => sum + value, 0);
  if (!(total > 0)) return values.map(() => 0);
  const exact = values.map((value) => (value / total) * 100);
  const whole = exact.map(Math.floor);
  const byRemainder = exact.map((_, index) => index).sort((a, b) => exact[b] - whole[b] - (exact[a] - whole[a]) || a - b);
  const left = 100 - whole.reduce((sum, value) => sum + value, 0);
  for (const index of byRemainder.slice(0, left)) whole[index] += 1;
  return whole;
}
