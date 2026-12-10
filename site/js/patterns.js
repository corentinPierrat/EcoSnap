// Synthetic test images for the self-test, same formulas as make_pattern in
// training/ecosnap_train.py: NHWC, RGB, values 0 to 255.

const PIXEL = {
  gray: () => [128, 128, 128],
  gradient: (x, y, size) => [(x * 255) / (size - 1), (y * 255) / (size - 1), 128],
  checker: (x, y) => {
    const v = (Math.floor(x / 32) + Math.floor(y / 32)) % 2 === 0 ? 255 : 0;
    return [v, v, v];
  },
};

export function makePattern(name, size = 224) {
  if (!Object.hasOwn(PIXEL, name)) throw new Error(`Unknown pattern: ${name}`);
  const pixel = PIXEL[name];
  const image = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      image.set(pixel(x, y, size), (y * size + x) * 3);
    }
  }
  return image;
}
