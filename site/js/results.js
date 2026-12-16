// Turns the model's probabilities into an answer: a bin, not a material.
// The model gives one probability per material. A bin's share is the sum over the materials
// that go in it, so a photo the model reads as paper or as cardboard still counts for "Recyclable".
//
// A bin is named once its share reaches its own bar (sureFrom in bins.json). Under every bar,
// the app says "Not sure". The bars differ because the bins do: five of the six materials are
// recyclable, so that share adds up fast, even on an object the model does not know. With one
// bar of 0.6 for both bins, 8 of the 20 other-waste photos of the TrashNet test set were named
// "Recyclable". With 0.85 and 0.5 it is 3 (see "Off the white board" in the README).

export function interpret(probs, labels, bins) {
  if (probs.length !== labels.length) {
    throw new Error(`Got ${probs.length} probabilities for ${labels.length} labels`);
  }
  const shares = Object.keys(bins.bins).map((bin) => ({ bin, share: 0 }));
  labels.forEach((label, index) => {
    shares.find((entry) => entry.bin === bins.classes[label].bin).share += probs[index];
  });
  // The largest share wins; on a tie, the bin that comes first in bins.json.
  const largest = (entries) => entries.reduce((winner, entry) => (entry.share > winner.share ? entry : winner));
  const sure = shares.filter(({ bin, share }) => share >= bins.bins[bin].sureFrom);
  // Unsure, the answer still carries the bin with the largest share.
  const best = largest(sure.length > 0 ? sure : shares);
  return { bin: best.bin, confidence: best.share, unsure: sure.length === 0, shares };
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
