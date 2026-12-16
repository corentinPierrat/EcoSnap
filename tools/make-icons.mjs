// Writes the app icons: the bins of site/data/bins.json side by side, each in its own colour,
// with the yellow of the photo button as a disc on their seam.
//
//   node tools/make-icons.mjs
//
// The PNG files are encoded with node:zlib alone, so there is no dependency.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { crc32, deflateSync } from "node:zlib";

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "site");
const OUT = path.join(SITE, "icons");
const rgb = (hex) => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));
const FIELDS = Object.values(JSON.parse(readFileSync(path.join(SITE, "data", "bins.json"), "utf8")).bins).map((bin) => rgb(bin.color));
const SIGNAL = rgb("#FFD500"); // --signal in site/styles.css
const DISC = 0.44; // the disc's diameter, as a share of the side
const ICONS = { "icon-192.png": 192, "icon-512.png": 512, "apple-touch-icon.png": 180 };
const SAMPLES = 4; // per axis and per pixel, to smooth the edge of the disc
// Written inside each file, so that an icon found on its own says where it comes from.
// "impeccable:prompt" is the key the design tooling looks for when it checks image origins.
const ORIGIN = "impeccable:prompt\0Drawn by tools/make-icons.mjs from the bin colours of site/data/bins.json. No source image.";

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
    chunk("tEXt", Buffer.from(ORIGIN, "latin1")),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

// The colour of one pixel: the mean of its samples, each one in the disc or in a field.
function icon(size) {
  const center = size / 2;
  const radius = (size * DISC) / 2;
  return (x, y) => {
    const sum = [0, 0, 0];
    for (let i = 0; i < SAMPLES; i++) {
      for (let j = 0; j < SAMPLES; j++) {
        const sx = x + (i + 0.5) / SAMPLES;
        const sy = y + (j + 0.5) / SAMPLES;
        const inDisc = (sx - center) ** 2 + (sy - center) ** 2 <= radius ** 2;
        const color = inDisc ? SIGNAL : FIELDS[Math.min(FIELDS.length - 1, Math.floor((sx / size) * FIELDS.length))];
        color.forEach((value, k) => (sum[k] += value));
      }
    }
    return sum.map((value) => Math.round(value / SAMPLES ** 2));
  };
}

mkdirSync(OUT, { recursive: true });
for (const [name, size] of Object.entries(ICONS)) {
  writeFileSync(path.join(OUT, name), png(size, icon(size)));
  console.log(`site/icons/${name}  ${size}x${size}`);
}
