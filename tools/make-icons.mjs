// Writes the app icons: a white disc, half the side across, on the EcoSnap green.
//
//   node tools/make-icons.mjs
//
// The PNG files are encoded with node:zlib alone, so there is no dependency.
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { crc32, deflateSync } from "node:zlib";

const OUT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "site", "icons");
const GREEN = [0x2e, 0x7d, 0x32];
const WHITE = [0xff, 0xff, 0xff];
const ICONS = { "icon-192.png": 192, "icon-512.png": 512, "apple-touch-icon.png": 180 };
const SAMPLES = 4; // per axis and per pixel, to smooth the edge of the disc

function chunk(type, data) {
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}

function png(size, colorAt) {
  const header = Buffer.alloc(13); // compression, filter and interlace methods stay 0
  header.writeUInt32BE(size, 0);
  header.writeUInt32BE(size, 4);
  header.writeUInt8(8, 8); // bits per channel
  header.writeUInt8(2, 9); // colour type 2: RGB
  const stride = 1 + size * 3; // every row starts with filter type 0
  const rows = Buffer.alloc(size * stride);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) rows.set(colorAt(x, y), y * stride + 1 + x * 3);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(rows, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

function disc(size) {
  const center = size / 2;
  const radius = size / 4;
  return (x, y) => {
    let inside = 0;
    for (let i = 0; i < SAMPLES; i++) {
      for (let j = 0; j < SAMPLES; j++) {
        const dx = x + (i + 0.5) / SAMPLES - center;
        const dy = y + (j + 0.5) / SAMPLES - center;
        if (dx * dx + dy * dy <= radius * radius) inside++;
      }
    }
    const share = inside / SAMPLES ** 2;
    return GREEN.map((green, k) => Math.round(green + (WHITE[k] - green) * share));
  };
}

mkdirSync(OUT, { recursive: true });
for (const [name, size] of Object.entries(ICONS)) {
  writeFileSync(path.join(OUT, name), png(size, disc(size)));
  console.log(`site/icons/${name}  ${size}x${size}`);
}
