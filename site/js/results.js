// Turns the model's probabilities into an answer.

// Below this confidence the app says "Not sure" instead of naming a class.
export const UNSURE_THRESHOLD = 0.6;

export function interpret(probs, labels, threshold = UNSURE_THRESHOLD) {
  if (probs.length !== labels.length) {
    throw new Error(`Got ${probs.length} probabilities for ${labels.length} labels`);
  }
  // Most likely first; on a tie, the class that comes first in the label order wins.
  const [best, second] = [...probs.keys()].sort((a, b) => probs[b] - probs[a] || a - b);
  return {
    label: labels[best],
    confidence: probs[best],
    unsure: probs[best] < threshold,
    runnerUp: { label: labels[second], confidence: probs[second] },
  };
}
