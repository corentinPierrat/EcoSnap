// Beijing sorting rules, read from data/bins.json: the model names a material, the rules say which bin it goes in.

export function validateBins(bins, labels) {
  const missing = labels.filter((label) => !Object.hasOwn(bins.classes ?? {}, label));
  if (missing.length > 0) throw new Error(`bins.json has no bin for: ${missing.join(", ")}`);
  for (const label of labels) {
    const { bin } = bins.classes[label];
    if (!Object.hasOwn(bins.bins ?? {}, bin)) throw new Error(`Unknown bin "${bin}" for ${label}`);
  }
}

export function binInfo(key, bins) {
  if (!Object.hasOwn(bins.bins, key)) throw new Error(`Unknown bin: ${key}`);
  const { nameEn, nameZh, color } = bins.bins[key];
  return { key, nameEn, nameZh, color };
}
