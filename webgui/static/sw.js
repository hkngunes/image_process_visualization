/* Keeps the browser build on the device, so it opens from there and works
   offline. webgui/build.py puts FILES in front of this: each file's path and
   the SHA-256 of its content.

   A file is stored under its path and hash, so a new version downloads only
   what changed. It takes over at once, even if an old page is still open in
   another tab; app.js then reloads the home page. */

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";  // as in worker.js
const APP_CACHE = "app";
const SCOPE = self.registration.scope;

const keyOf = (path) => `${SCOPE}${path}?${FILES[path]}`;

async function storeFile(cache, path) {
  if (await cache.match(keyOf(path))) return;
  const response = await fetch(SCOPE + path, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  const digest = await crypto.subtle.digest("SHA-256", await response.clone().arrayBuffer());
  const hash = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  // Just after publishing, the host may still send the old file. Try again on a later visit.
  if (hash !== FILES[path]) throw new Error(`${path} is not the expected version`);
  await cache.put(keyOf(path), response);
}

async function storeApp() {
  const cache = await caches.open(APP_CACHE);
  await Promise.all(Object.keys(FILES).map((path) => storeFile(cache, path)));
}

/* Other sites of the same address have caches too, which are not ours to delete. */
async function removeOld() {
  for (const name of await caches.keys()) {
    if (name.includes("/pyodide/") && name !== PYODIDE) await caches.delete(name);
  }
  const cache = await caches.open(APP_CACHE);
  const current = new Set(Object.keys(FILES).map(keyOf));
  for (const request of await cache.keys()) {
    if (!current.has(request.url)) await cache.delete(request);
  }
}

async function storePython() {
  const cache = await caches.open(PYODIDE);
  const store = async (name) => {
    const stored = await cache.match(PYODIDE + name);
    if (stored) return stored;
    const response = await fetch(PYODIDE + name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    await cache.put(PYODIDE + name, response.clone());
    return response;
  };
  const { packages } = await (await store("pyodide-lock.json")).json();
  const needed = new Set(["numpy", "pillow"]);
  for (const name of needed) packages[name].depends.forEach((other) => needed.add(other));
  await Promise.all([
    "pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip",
    ...Array.from(needed, (name) => packages[name].file_name),
  ].map(store));
}

async function answer(request, key, cacheName) {
  const cache = await caches.open(cacheName);
  return (await cache.match(key)) || fetch(request);
}

oninstall = (event) => event.waitUntil(storeApp().then(() => skipWaiting()));
onactivate = (event) => event.waitUntil(removeOld().then(() => clients.claim()));
onmessage = (event) => {
  if (event.data === "store python") event.waitUntil(storePython());
};
onfetch = (event) => {
  const { request } = event;
  const url = request.url.split(/[?#]/)[0];
  if (request.method !== "GET") return;
  if (url.startsWith(PYODIDE)) {
    event.respondWith(answer(request, url, PYODIDE));
  } else if (url.startsWith(SCOPE)) {
    const path = url.slice(SCOPE.length) || "index.html";
    if (Object.hasOwn(FILES, path)) event.respondWith(answer(request, keyOf(path), APP_CACHE));
  }
};
