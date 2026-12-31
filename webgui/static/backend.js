"use strict";

/* Where requests go. Normally to the Python server that sent this page. In
   the build made by webgui/build.py there is no server: Python runs in a
   worker inside the browser and gets the same requests. */
const PYTHON_IN_BROWSER = document.documentElement.dataset.python === "browser";

const python = { worker: null, waiting: new Map(), next: 0, failed: null, onProgress: () => {} };

function startPython() {
  if (!PYTHON_IN_BROWSER || python.worker) return;
  python.failed = null;
  python.worker = new Worker("worker.js", { type: "module" });
  python.worker.onmessage = ({ data }) => {
    if (data.progress !== undefined) {
      python.onProgress(data.progress);
      if (!data.progress) storePython();  // it has started
    } else if (data.failed) {
      stopPython(data.failed);
    } else {
      python.waiting.get(data.id).resolve(new Response(data.body, { status: data.status, headers: data.headers }));
      python.waiting.delete(data.id);
    }
  };
  python.worker.onerror = () => stopPython("this browser may be too old");
}

function stopPython(reason) {
  python.worker.terminate();
  python.worker = null;  // the next request tries again
  python.onProgress("");
  const error = new Error(`Python could not start (${reason}). Check the connection and reload the page.`);
  for (const { reject } of python.waiting.values()) reject(error);
  python.waiting.clear();
}

/* sw.js keeps the app on the device. Python is large, so only for those who
   use it or have installed the app. */
function storePython() {
  navigator.serviceWorker?.ready.then(({ active }) => active.postMessage("store python"));
}

if (PYTHON_IN_BROWSER && navigator.serviceWorker) {
  addEventListener("load", () => {
    navigator.serviceWorker.register("sw.js").catch((err) => console.warn("Not stored for offline use:", err));
  });
  const installed = () => {
    storePython();
    navigator.storage?.persist?.();  // ask the browser not to clear it when space is short
  };
  addEventListener("appinstalled", installed);
  if (matchMedia("(display-mode: standalone)").matches) installed();
}

async function callBackend(url, options = {}) {
  if (!PYTHON_IN_BROWSER) return fetch(url, options);
  if (url === "api/config") return fetch("config.json");
  startPython();
  const body = options.body ? await options.body.arrayBuffer() : null;
  return new Promise((resolve, reject) => {
    const id = python.next++;
    python.waiting.set(id, { resolve, reject });
    python.worker.postMessage({ id, method: options.method || "GET", url, body });
  });
}
