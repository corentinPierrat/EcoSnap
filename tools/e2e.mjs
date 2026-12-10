// Browser checks in Safari through WebDriver, with no dependency.
//
//   node tools/e2e.mjs selftest   runs site/selftest.html and prints its results
//   node tools/e2e.mjs offline    loads the app, stops the HTTP server, reloads the app
//
// Serves site/ on http://127.0.0.1:8123 and drives Safari with safaridriver on
// port 4444. Needs `sudo safaridriver --enable` once on the Mac.
import { spawn } from "node:child_process";
import { once } from "node:events";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SITE_PORT = 8123;
const DRIVER_PORT = 4444;
const SITE = `http://127.0.0.1:${SITE_PORT}`;
const DRIVER = `http://127.0.0.1:${DRIVER_PORT}`;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function start(command, args) {
  const child = spawn(command, args, { cwd: ROOT, stdio: ["ignore", "ignore", "pipe"] });
  child.log = "";
  child.stderr.on("data", (chunk) => {
    child.log = (child.log + chunk).slice(-2000);
  });
  return child;
}

function startServer() {
  return start("python3", ["-m", "http.server", String(SITE_PORT), "--bind", "127.0.0.1", "--directory", "site"]);
}

async function stop(child) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  const exited = once(child, "exit");
  child.kill();
  await exited;
}

async function waitUntilUp(url, child, what, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`${what} exited: ${child.log.trim() || `code ${child.exitCode}`}`);
    try {
      if ((await fetch(url)).ok) return;
    } catch {
      // not listening yet
    }
    await sleep(200);
  }
  throw new Error(`${what} did not answer on ${url}`);
}

async function webdriver(method, route, body) {
  const response = await fetch(`${DRIVER}${route}`, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const json = await response.json();
  if (!response.ok) throw new Error(`WebDriver ${method} ${route}: ${json.value?.message ?? response.status}`);
  return json.value;
}

class Browser {
  static async open() {
    const session = await webdriver("POST", "/session", { capabilities: { alwaysMatch: { browserName: "safari" } } });
    return new Browser(session.sessionId);
  }

  constructor(id) {
    this.id = id;
  }

  go(url) {
    return webdriver("POST", `/session/${this.id}/url`, { url });
  }

  reload() {
    return webdriver("POST", `/session/${this.id}/refresh`, {});
  }

  run(script, ...args) {
    return webdriver("POST", `/session/${this.id}/execute/sync`, { script, args });
  }

  close() {
    return webdriver("DELETE", `/session/${this.id}`);
  }
}

// Calls check() every intervalMs until it returns something truthy; null after timeoutMs.
async function poll(check, timeoutMs, intervalMs = 1000) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const value = await check();
    if (value) return value;
    if (Date.now() >= deadline) return null;
    await sleep(intervalMs);
  }
}

function printTable(rows) {
  const format = (value, digits) => (typeof value === "number" ? value.toFixed(digits) : "-");
  const header = ["model", "accelerator", "pattern", "maxAbsDiff", "medianMs", "result"];
  const lines = rows.map((r) => [
    r.model,
    r.accelerator,
    r.pattern,
    format(r.maxAbsDiff, 4),
    format(r.medianMs, 1),
    r.ok ? "ok" : `FAIL${r.error ? `: ${r.error}` : ""}`,
  ]);
  const widths = header.map((h, i) => Math.max(h.length, ...lines.map((line) => line[i].length)));
  for (const line of [header, ...lines]) {
    console.log(line.map((cell, i) => (i < line.length - 1 ? cell.padEnd(widths[i]) : cell)).join("  "));
  }
}

async function selftest(browser) {
  await browser.go(`${SITE}/selftest.html`);
  const outcome = await poll(
    () => browser.run("return window.__selftest && window.__selftest.done ? window.__selftest : null"),
    120000,
  );
  if (!outcome) {
    console.log("FAIL: no self-test result after 120 s");
    return false;
  }
  printTable(outcome.results);
  console.log(outcome.pass ? "PASS" : `FAIL${outcome.error ? `: ${outcome.error}` : ""}`);
  return outcome.pass;
}

const STATUS = "const s = document.querySelector('#status'); return s && { state: s.dataset.state, text: s.textContent };";

// The app must come up from the service worker cache alone once the server is gone.
async function offline(browser, { server }) {
  let status = null;
  const isReady = async () => {
    status = await browser.run(STATUS);
    return status?.state === "ready";
  };
  const isControlled = () => browser.run("return navigator.serviceWorker.controller !== null");
  const fail = (what) => {
    console.log(`FAIL: ${what} (status: ${status ? `${status.state}, "${status.text}"` : "no #status"})`);
    return false;
  };

  await browser.go(`${SITE}/index.html`);
  if (!(await poll(isReady, 60000))) return fail("the app was not ready after 60 s with the server running");
  if (!(await poll(isControlled, 30000))) {
    await browser.reload();
    if (!(await poll(isControlled, 30000))) return fail("no service worker controls the page, even after a reload");
    if (!(await poll(isReady, 60000))) return fail("the app was not ready after the reload");
  }

  await stop(server);
  const down = await fetch(`${SITE}/`).then(() => false, () => true);
  if (!down) return fail("the HTTP server still answers after being stopped");

  await browser.reload();
  if (!(await poll(isReady, 30000))) return fail("the app was not ready 30 s after the server stopped");
  console.log("PASS: app ready with the server stopped");
  return true;
}

const MODES = { selftest, offline };

async function main() {
  const mode = process.argv[2];
  if (!Object.hasOwn(MODES, mode)) {
    console.error(`usage: node tools/e2e.mjs <${Object.keys(MODES).join("|")}>`);
    process.exit(2);
  }
  const context = { server: startServer() };
  const driver = start("safaridriver", ["-p", String(DRIVER_PORT)]);
  let browser;
  try {
    await waitUntilUp(`${SITE}/`, context.server, "the HTTP server");
    await waitUntilUp(`${DRIVER}/status`, driver, "safaridriver");
    browser = await Browser.open();
    process.exitCode = (await MODES[mode](browser, context)) ? 0 : 1;
  } finally {
    await browser?.close().catch(() => {});
    context.server.kill();
    driver.kill();
  }
}

main().catch((error) => {
  console.error(`FAIL: ${error.message}`);
  process.exitCode = 1;
});
