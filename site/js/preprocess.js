// Same preprocessing as training: centered square crop, then a 224x224 resize (done by the canvas).

export function centerCropRect(width, height) {
  const size = Math.min(width, height);
  return { sx: Math.floor((width - size) / 2), sy: Math.floor((height - size) / 2), size };
}

// Canvas pixels (RGBA, 0..255) to the model input: RGB float32 in NHWC order, values 0..255.
export function rgbaToInput(rgba, size = 224) {
  if (rgba.length !== size * size * 4) {
    throw new Error(`Expected ${size * size * 4} RGBA values, got ${rgba.length}`);
  }
  const input = new Float32Array(size * size * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    input[j] = rgba[i];
    input[j + 1] = rgba[i + 1];
    input[j + 2] = rgba[i + 2];
  }
  return input;
}
