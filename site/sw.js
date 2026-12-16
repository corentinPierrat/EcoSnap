const CACHE = "ecosnap-v6";
const PRECACHE = [
  "./",
  "./index.html",
  "./styles.css",
  "./manifest.webmanifest",
  "./fonts/archivo.woff2",
  "./fonts/noto-sans-sc-bins.woff2",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/apple-touch-icon.png",
  "./data/bins.json",
  "./js/app.js",
  "./js/benchmark.js",
  "./js/bins.js",
  "./js/classifier.js",
  "./js/preprocess.js",
  "./js/results.js",
  "./model/ecosnap.tflite",
  "./model/labels.json",
  "./vendor/litertjs/core.js",
  "./vendor/litertjs/wasm-utils.js",
  "./vendor/litertjs/wasm/litert_wasm_internal.js",
  "./vendor/litertjs/wasm/litert_wasm_internal.wasm",
  "./vendor/litertjs/wasm/litert_wasm_compat_internal.js",
  "./vendor/litertjs/wasm/litert_wasm_compat_internal.wasm"
];

// Offline mode. Every file the app needs is cached at install, then served from
// the cache: a change to any of them needs a new CACHE name, or phones keep the
// old copy.

self.addEventListener("install", (event) => {
  // "no-cache" revalidates each file with the server, so a new version never
  // stores a stale copy from the HTTP cache, and an unchanged file costs a 304.
  const requests = PRECACHE.map((url) => new Request(url, { cache: "no-cache" }));
  event.waitUntil(
    caches
      .open(CACHE)
      .then((cache) => cache.addAll(requests))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  // Only EcoSnap caches: other sites on the same github.io origin share this storage.
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((key) => key.startsWith("ecosnap-") && key !== CACHE).map((key) => caches.delete(key))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || new URL(request.url).origin !== self.location.origin) return;
  event.respondWith(caches.match(request, { ignoreSearch: true }).then((cached) => cached ?? fetch(request)));
});
