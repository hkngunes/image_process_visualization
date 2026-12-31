/* Runs the Python side of the GUI in the browser. See backend.js. */

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const MAX_SIDE = 800;  // phones are slower than the computers the server runs on

const progress = (text) => postMessage({ progress: text });

async function start() {
  const stored = await self.caches?.match(`${PYODIDE}pyodide.asm.wasm`);
  progress(stored ? "Starting Python" : "Downloading Python, about 10 MB the first time");
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const [pyodide, app] = await Promise.all([
    loadPyodide({ indexURL: PYODIDE, packages: ["numpy", "pillow"] }),
    fetch("app.zip").then((r) => {
      if (!r.ok) throw new Error(`app.zip: ${r.status}`);
      return r.arrayBuffer();
    }),
  ]);
  progress("Starting Python");
  pyodide.unpackArchive(app, "zip", { extractDir: "/app" });
  const handle = pyodide.runPython(`
import sys
sys.path.insert(0, "/app")
from webgui import api
api.MAX_SIDE = ${MAX_SIDE}
_api = api.Api()

def handle(method, url, body):
    reply = _api.handle(method, url, body.to_bytes() if body else b"")
    return reply.status, {"Content-Type": reply.mime, **reply.headers}, reply.body
handle`);
  progress("");
  return handle;
}

const ready = start();
ready.catch((err) => postMessage({ failed: err.message }));

onmessage = async ({ data: { id, method, url, body } }) => {
  const handle = await ready.catch(() => null);
  if (!handle) return;  // backend.js has been told already
  const reply = handle(method, url, body && new Uint8Array(body));
  const [status, headers, bytes] = reply.toJs({ dict_converter: Object.fromEntries });
  reply.destroy();
  postMessage({ id, status, headers, body: bytes }, [bytes.buffer]);
};
