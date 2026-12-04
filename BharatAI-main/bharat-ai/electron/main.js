/* Bharat AI desktop shell (Part 6B).
 * Starts (1) the bundled Ollama, (2) the bundled backend, waits until both answer, then opens the UI window.
 * Everything runs on 127.0.0.1. The window refuses to navigate anywhere else and blocks all other network requests.
 * Development (no bundle): `npm start` uses an Ollama already running and `python backend/bharat_server.py`.
 */
const { app, BrowserWindow, dialog, session, shell } = require("electron");
const { spawn } = require("child_process");
const net = require("net");
const http = require("http");
const fs = require("fs");
const path = require("path");

const packaged = app.isPackaged;
const res = packaged ? process.resourcesPath : path.join(__dirname, "resources");
const children = [];
let win = null;

function freePort() {
  return new Promise((ok, bad) => { const s = net.createServer(); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => ok(p)); }); s.on("error", bad); });
}
function get(url) {
  return new Promise(ok => { const r = http.get(url, { timeout: 1500 }, resp => { resp.resume(); ok(resp.statusCode); }); r.on("error", () => ok(0)); r.on("timeout", () => { r.destroy(); ok(0); }); });
}
async function waitFor(url, ms, label) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { if ((await get(url)) === 200) return true; await new Promise(r => setTimeout(r, 700)); }
  throw new Error(label + " did not start within " + Math.round(ms / 1000) + " seconds.");
}
function run(cmd, args, env, label) {
  const p = spawn(cmd, args, { env: { ...process.env, ...env }, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });
  const log = fs.createWriteStream(path.join(app.getPath("userData"), label + ".log"), { flags: "a" });
  p.stdout.pipe(log); p.stderr.pipe(log); p.on("error", e => log.write("spawn error: " + e + "\n"));
  children.push(p); return p;
}

async function startServices() {
  const ollamaExe = path.join(res, "ollama", "ollama.exe");
  const env = { OLLAMA_HOST: "127.0.0.1:11434", OLLAMA_MAX_LOADED_MODELS: "2", OLLAMA_NUM_PARALLEL: "1", OLLAMA_NO_CLOUD: "1" };
  if (fs.existsSync(ollamaExe)) {
    if ((await get("http://127.0.0.1:11434/api/tags")) !== 200) {           // not already running
      run(ollamaExe, ["serve"], { ...env, OLLAMA_MODELS: path.join(res, "ollama-models") }, "ollama");
    }
  }
  await waitFor("http://127.0.0.1:11434/api/tags", 60000, "The AI engine (Ollama)");
  const port = await freePort();
  const server = path.join(res, "backend", "bharat-server.exe");
  const tess = path.join(res, "tesseract");
  const benv = fs.existsSync(path.join(tess, "tesseract.exe")) ? { BHARAT_TESSERACT: path.join(tess, "tesseract.exe"), TESSDATA_PREFIX: path.join(tess, "tessdata") } : {};
  if (fs.existsSync(server)) run(server, ["--port", String(port)], benv, "backend");
  else run(process.env.BHARAT_PYTHON || "python", [path.join(__dirname, "..", "backend", "bharat_server.py"), "--port", String(port)], benv, "backend");
  await waitFor(`http://127.0.0.1:${port}/health`, 90000, "The Bharat AI backend");
  return port;
}

function lockDownNetwork(port) {
  const ok = u => /^(http:\/\/(127\.0\.0\.1|localhost)(:\d+)?\/|devtools:|data:|blob:|file:)/i.test(u);
  session.defaultSession.webRequest.onBeforeRequest((d, cb) => cb({ cancel: !ok(d.url) }));
  win.webContents.on("will-navigate", (e, u) => { if (!u.startsWith(`http://127.0.0.1:${port}/`)) e.preventDefault(); });
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
}

async function createWindow() {
  win = new BrowserWindow({ width: 1280, height: 860, title: "Bharat AI", backgroundColor: "#f6f5f2",
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, preload: path.join(__dirname, "preload.js") } });
  win.setMenuBarVisibility(false);
  win.loadURL("data:text/html;charset=utf-8," + encodeURIComponent("<body style='font:18px Segoe UI;padding:40px'>Starting Bharat AI... the first start can take a minute.</body>"));
  try {
    const port = await startServices();
    lockDownNetwork(port);
    await win.loadURL(`http://127.0.0.1:${port}/`);
  } catch (e) {
    const logs = app.getPath("userData");
    await dialog.showMessageBox({ type: "error", title: "Bharat AI could not start", message: String(e.message || e),
      detail: "Log files are in:\n" + logs + "\n\nCheck ollama.log and backend.log." });
    app.quit();
  }
}

function killAll() { for (const p of children) { try { p.kill(); } catch {} } }
app.whenReady().then(createWindow);
app.on("window-all-closed", () => { killAll(); app.quit(); });
app.on("before-quit", killAll);
