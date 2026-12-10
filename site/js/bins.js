// Beijing sorting rules, read from data/bins.json: the model names the material, the rules pick the bin.

export function validateBins(bins, labels) {
  const missing = labels.filter((label) => !Object.hasOwn(bins.classes ?? {}, label));
  if (missing.length > 0) throw new Error(`bins.json has no bin for: ${missing.join(", ")}`);
}

export function binFor(label, bins) {
  if (!Object.hasOwn(bins.classes, label)) throw new Error(`Unknown class: ${label}`);
  const { bin, tip } = bins.classes[label];
  if (!Object.hasOwn(bins.bins, bin)) throw new Error(`Unknown bin "${bin}" for ${label}`);
  const { nameEn, nameZh, color } = bins.bins[bin];
  return { bin, nameEn, nameZh, color, tip };
}
