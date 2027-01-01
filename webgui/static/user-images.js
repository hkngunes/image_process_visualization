"use strict";

/* The user's own images, listed next to the demo images. Only references are
   kept where possible: with the server the path (webgui/user_images.py), in the
   browser a file handle. An entry is {key, name, kind, path}:

   kind "path":    a file of this computer, at path
        "handle":  a file the browser may read again after asking
        "copy":    a copy in this browser, where handles do not exist
        "restored": a copy in the app's folder, from a backup

   More parts of an entry: added (time), thumb (a small picture as data: address, or ""),
   and missing (it could not be opened, as far as known).

   With the server both lists can be in use, as the page may be open on another
   device, through a tunnel. That device's files go to the browser's list.

   The functions below are used by backup.js as well. */
const MAX_FILE_MB = 30;
const IMAGE_ENDINGS = [".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"];

const userImages = {
  list: [],              // as last read
  unreadable: new Set(), // keys that could not be opened
  session: [],           // entries with a file, which the browser could not store
  noHandles: false,      // the browser's file window exists, but does not work here
  reading: 0,            // counts lists being read, to keep the latest
  folder: 0,             // the same for folders
};

/* All entries, the newest first. */
async function listUserImages() {
  const [here, inBrowser] = await Promise.all([serverImages(), browserImages().catch(() => [])]);
  const missing = ({ key, available }) => available === false || userImages.unreadable.has(key);
  return [...here, ...inBrowser, ...userImages.session].sort((a, b) => b.added - a.added)
    .map((entry) => ({ ...entry, missing: missing(entry) }));
}

/* The file as a File. Throws an Error with a text for the user if it was moved
   or is not permitted. May ask for permission, so call it after a press. */
async function readUserImage(key) {
  const has = (list) => list.find((entry) => entry.key === key);
  const entry = has(userImages.list) || has(await listUserImages());
  if (!entry) throw new Error(t("This image is no longer in the list."));
  try {
    const file = entry.session ? entry.file : await (onServer(key) ? readFromServer : readFromBrowser)(entry);
    userImages.unreadable.delete(key);
    return file;
  } catch (err) {
    if (!err.offline) userImages.unreadable.add(key);
    throw new Error(err.offline ? err.message : `${entry.name}: ${err.message}`);
  }
}

/* Takes it off the list. Never deletes the user's file. */
async function removeUserImage(key) {
  if (onServer(key)) {
    await request(`api/user-images/${key}`, { method: "DELETE" });
  } else if (userImages.session.some((entry) => entry.key === key)) {
    userImages.session = userImages.session.filter((entry) => entry.key !== key);
  } else {
    await inImagesDb("readwrite", (entries, files) => { entries.delete(key); files.delete(key); });
  }
  userImages.unreadable.delete(key);
  await listChanged();
}

/* Replaces the list by that of a backup: [{key, name, kind, path, file}], file
   being a Blob. Where the original can still be reached it is used,
   otherwise the given file is kept. Returns the names that could not be restored. */
async function restoreUserImages(images) {
  const now = Date.now();
  const old = await browserImages().catch(() => []);
  const entries = [], others = [];
  for (const [n, image] of images.entries()) {
    const text = (value, length) => (typeof value === "string" ? value : "").slice(0, length);
    const added = now - n;
    const known = image.kind === "handle" && old.find(({ key, handle }) => handle && key === image.key);
    if (known && await canReach(known.handle)) entries.push({ ...known, added });
    else others.push({ name: text(image.name, 200) || "image", path: text(image.path, 4096), file: image.file, added });
  }
  let failed;
  if (await onThisComputer()) {
    failed = await restoreOnServer(others);
    if (old.length) await replaceInBrowser(entries).catch(console.warn);
  } else {
    failed = await restoreAsCopies(others, entries, old);
  }
  userImages.session = [];
  userImages.unreadable.clear();
  await listChanged();
  return failed;
}

/* ---------- with the server: paths ---------- */

const onServer = (key) => /^[pc][0-9a-f]{32}$/.test(key);
const sendJson = (url, value) => getJson(url, { method: "POST", body: JSON.stringify(value) });

const serverImages = async () => (await onThisComputer() ? (await getJson("api/user-images")).images : []);

async function readFromServer({ key, name }) {
  const blob = await (await request(`api/user-images/${key}`)).blob();
  return new File([blob], name, { type: blob.type });
}

/* The server tells which originals it cannot read. Only those are sent. */
async function restoreOnServer(images) {
  const failed = [];
  for (let tries = 0; tries < 3; tries++) {
    const { missing } = await sendJson("api/user-images/list", { images: images.map(({ file, ...image }) => image) });
    if (!missing.length) return failed;
    for (const n of missing) {
      try {
        if (!(images[n].file instanceof Blob)) throw Object.assign(new Error(), { status: 400 });
        Object.assign(images[n], await getJson("api/user-images/copies", { method: "POST", body: images[n].file }));
      } catch (err) {
        if (![400, 413].includes(err.status)) throw err;
        failed.push(images[n].name);
        images[n] = null;  // it is no image
      }
    }
    images = images.filter(Boolean);
  }
  throw new Error(t("The images could not be restored. Your list has not changed."));
}

/* ---------- in the browser: handles, or copies ---------- */

/* Two stores: "entries", and "files" with the content of the copies by key. */
function openImagesDb() {
  return new Promise((resolve, reject) => {
    const opening = indexedDB.open("image-algorithms-images", 1);
    opening.onupgradeneeded = () => {
      opening.result.createObjectStore("entries", { keyPath: "key" });
      opening.result.createObjectStore("files");
    };
    opening.onsuccess = () => resolve(opening.result);
    opening.onerror = () => reject(opening.error);
  });
}

/* Does all of work or nothing. Returns the result of the request that work returns. */
async function inImagesDb(mode, work) {
  const db = await openImagesDb();
  try {
    return await new Promise((resolve, reject) => {
      const transaction = db.transaction(["entries", "files"], mode);
      let asked;
      transaction.oncomplete = () => resolve(asked?.result);
      transaction.onabort = () => reject(transaction.error);
      try {
        asked = work(transaction.objectStore("entries"), transaction.objectStore("files"));
      } catch (err) {
        reject(err);
        transaction.abort();
      }
    });
  } finally {
    db.close();
  }
}

const browserImages = () => inImagesDb("readonly", (entries) => entries.getAll());

async function canReach(handle) {
  try {
    if (await handle.queryPermission() === "granted") await handle.getFile();
    return true;
  } catch {
    return false;
  }
}

async function readFromBrowser({ key, name, handle }) {
  if (!handle) {
    const content = await inImagesDb("readonly", (_, files) => files.get(key));
    if (!content) throw new Error(t("This image is no longer in the list."));
    return new File([content], name, { type: imageType(content) });
  }
  const allowed = async () => await handle.queryPermission() === "granted" || await handle.requestPermission() === "granted";
  if (!await allowed().catch(() => false)) {
    throw new Error(t("The browser was not allowed to open this file. Choose it again and allow it."));
  }
  try {
    return await handle.getFile();
  } catch {
    throw new Error(t("This file was moved or deleted."));
  }
}

/* Remembers a file the browser has opened. id is the one Python gave it, made
   from its content. Returns the entry. */
async function rememberInBrowser(file, handle, id, picture) {
  const entry = { key: id, name: file.name, kind: "copy", path: "", added: Date.now(), thumb: await smallPicture(picture) };
  if (handle) {
    const linked = { ...entry, key: randomKey(), kind: "handle", handle };
    try {
      for (const other of await browserImages()) {
        if (other.handle && await other.handle.isSameEntry(handle)) linked.key = other.key;
      }
      await inImagesDb("readwrite", (entries, files) => {
        entries.put(linked);
        entries.delete(id);  // a copy of the same image is not needed any more
        files.delete(id);
      });
      return linked;
    } catch {
      // The handle cannot be stored, such as in a private window. A copy may be.
    }
  }
  try {
    const content = await file.arrayBuffer();
    await inImagesDb("readwrite", (entries, files) => { entries.put(entry); files.put(content, id); });
    return entry;
  } catch {
    const kept = { ...entry, session: true, file };
    userImages.session = [kept, ...userImages.session.filter(({ key }) => key !== id)];
    return kept;
  }
}

/* Stores the content first, one by one. Then the list changes at once, to the
   given entries and these. */
async function restoreAsCopies(images, entries, old) {
  const failed = [], stored = [];
  try {
    for (const { file, ...image } of images) {
      const content = file instanceof Blob && file.size <= MAX_FILE_MB * 2 ** 20 ? await file.arrayBuffer() : null;
      const type = content && imageType(content);
      const thumb = type ? await smallPicture(new Blob([content], { type })) : "";
      if (!thumb && type !== "image/tiff") {  // browsers do not show TIFF, but Python reads it
        failed.push(image.name);
        continue;
      }
      const key = await contentKey(content);
      if (entries.some((entry) => entry.key === key)) continue;
      if (!old.some((entry) => entry.key === key)) stored.push(key);
      await inImagesDb("readwrite", (_, files) => files.put(content, key));
      entries.push({ ...image, key, kind: "copy", thumb });
    }
    if (old.length || entries.length) await replaceInBrowser(entries.sort((a, b) => b.added - a.added));
  } catch (err) {
    console.warn(err);
    await inImagesDb("readwrite", (_, files) => stored.forEach((key) => files.delete(key))).catch(() => {});
    throw new Error(t("The images could not be restored. Your list has not changed."));
  }
  return failed;
}

/* Replaces the list and deletes the copies it no longer needs. */
function replaceInBrowser(list) {
  const used = new Set(list.map(({ key }) => key));
  return inImagesDb("readwrite", (entries, files) => {
    entries.clear();
    for (const entry of list) entries.put(entry);
    files.getAllKeys().onsuccess = ({ target }) => {
      for (const key of target.result) if (!used.has(key)) files.delete(key);
    };
  });
}

const hex = (bytes) => Array.from(new Uint8Array(bytes), (b) => b.toString(16).padStart(2, "0")).join("");
const randomKey = () => `h${hex(crypto.getRandomValues(new Uint8Array(8)))}`;

/* As Python makes it (api.py). crypto.subtle is missing on pages without https. */
async function contentKey(content) {
  return crypto.subtle ? `u${hex(await crypto.subtle.digest("SHA-256", content)).slice(0, 16)}` : randomKey();
}

/* From the first bytes, since browsers cannot open every kind that Python can. "" if it is no image. */
function imageType(content) {
  const start = String.fromCharCode(...new Uint8Array(content, 0, Math.min(12, content.byteLength)));
  const [, type] = [[/^\xff\xd8\xff/, "jpeg"], [/^\x89PNG/, "png"], [/^GIF8/, "gif"], [/^BM/, "bmp"],
    [/^RIFF[^]{4}WEBP/, "webp"], [/^(II[*+]\0|MM\0[*+])/, "tiff"]].find(([pattern]) => pattern.test(start)) || [];
  return type ? `image/${type}` : "";
}

/* A small picture for the list, as a data: address, or "" if the browser cannot show it. */
async function smallPicture(blob) {
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
    const scale = Math.min(1, 128 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = el("canvas", {
      width: Math.max(1, Math.round(img.naturalWidth * scale)), height: Math.max(1, Math.round(img.naturalHeight * scale)),
    });
    canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.75);
  } catch {
    return "";
  } finally {
    URL.revokeObjectURL(url);
  }
}

/* ---------- opening images ---------- */

/* Opens an image for an input. Meanwhile, and if it fails, the current one stays.
   after(image) may still add to it. */
async function openImage(name, readFile, after = () => {}) {
  const ui = inputUi[name];
  if (!ui) return;
  const turn = ++ui.turn;
  const current = () => inputUi[name] === ui && ui.turn === turn;  // no other image or page was chosen meanwhile
  $("error").textContent = "";
  ui.picker.setAttribute("aria-busy", "true");
  try {
    const { picture, ...image } = await upload(await readFile());
    await after(image, picture);
    if (current()) setImage(name, image);
  } catch (err) {
    if (current()) $("error").textContent = err.message;
  } finally {
    if (current() || ui.turn === turn + 1) ui.picker.removeAttribute("aria-busy");
  }
}

/* One from the list. */
async function openUserImage(name, key) {
  await openImage(name, () => readUserImage(key), (image) => { image.key = key; });
  await showUserImages();  // it may have become available, or the opposite
}

/* A new one, chosen with the browser. */
async function addImage(name, readFile, handle) {
  $("files-dialog").close();
  let entry;
  await openImage(name, readFile, async (image, picture) => {
    entry = await rememberInBrowser(image.sent, handle, image.id, picture);
    image.key = entry.key;
    userImages.unreadable.delete(entry.key);
  });
  if (!entry) return;
  await listChanged();
  tell(entry.session ? t("This image could not be remembered: the browser's storage is blocked or full.")
    : entry.handle ? t("Remembered for next time. Only a reference to your file is kept, not a copy.")
      : t("Remembered for next time. This browser cannot refer to a file, so a copy is kept in it."));
}

/* Python forgets older images, and all when the server restarts. Sends those of
   this request again. */
async function sendAgain(url) {
  const query = decodeURIComponent(url.split("?")[1] || "");  // the steps of the lab hold some of the ids
  const images = Object.values(state.images).filter((image) => image.sent && query.includes(image.id));
  try {
    for (const { sent } of images) await getJson("api/images", { method: "POST", body: sent });
  } catch {
    return false;  // the file has changed since
  }
  return images.length > 0;
}

/* The Upload button. */
async function chooseImage(name) {
  state.uploadTo = name;
  if (!await onThisComputer()) return chooseWithBrowser();
  $("files-list").replaceChildren();
  $("files-folder").textContent = "";
  $("files-dialog").showModal();
  showFolder(null);
}

async function chooseWithBrowser() {
  const name = state.uploadTo;
  if (typeof showOpenFilePicker === "function" && !userImages.noHandles) {
    try {
      const [handle] = await showOpenFilePicker({ types: [{ description: t("Images"), accept: { "image/*": IMAGE_ENDINGS } }] });
      addImage(name, () => handle.getFile(), handle);
      return;
    } catch (err) {
      if (err.name === "AbortError") return;  // closed without choosing
      userImages.noHandles = true;
    }
  }
  $("file").click();
}

/* ---------- folders of this computer ---------- */

function icon(path) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("aria-hidden", "true");
  svg.append(document.createElementNS("http://www.w3.org/2000/svg", "path"));
  svg.firstChild.setAttribute("d", path);
  return svg;
}
const FOLDER_ICON = "M2.5 5.5v10h15v-8.5h-8l-2-2h-5z";
const IMAGE_ICON = "M3 4h14v12H3zM3 13.5l4-4 3.5 3.5 2.5-2.5 4 4M12.5 7.6h.1";
const EDIT_ICON = "M4 16l.8-3.5 8.4-8.4 2.7 2.7-8.4 8.4zM11.6 5.7l2.7 2.7";

/* null is where the last image was chosen. */
async function showFolder(folder) {
  const mine = ++userImages.folder;
  $("files-message").textContent = "";
  try {
    const place = await sendJson("api/files", { folder });
    if (mine !== userImages.folder) return;
    $("files-folder").textContent = place.folder || t("Drives");
    $("files-up").disabled = place.parent === null;
    $("files-up").onclick = () => showFolder(place.parent);
    const row = ({ name, path }, shape, open) => {
      const button = el("button", { type: "button" }, icon(shape), el("span", { textContent: name }));
      button.onclick = () => open(path);
      return el("li", {}, button);
    };
    $("files-list").replaceChildren(...place.folders.map((f) => row(f, FOLDER_ICON, showFolder)),
      ...place.images.map((f) => row(f, IMAGE_ICON, rememberPath)));
    $("files-list").scrollTop = 0;
    if (!$("files-list").children.length) $("files-message").textContent = t("Nothing to choose in this folder.");
    if (place.more) $("files-message").textContent = t(`${place.more} more are not shown.`);
    ($("files-list").querySelector("button") || $("files-close")).focus();
  } catch (err) {
    if (mine === userImages.folder) $("files-message").textContent = err.message;
  }
}

async function rememberPath(path) {
  const name = state.uploadTo;
  const mine = ++userImages.folder;
  $("files-message").textContent = "";
  try {
    const { key } = await sendJson("api/user-images", { path });
    userImages.unreadable.delete(key);
    await listChanged();
    if (mine !== userImages.folder) return;  // closed, or another one was pressed
    $("files-dialog").close();
    openUserImage(name, key);
  } catch (err) {
    if (mine === userImages.folder) $("files-message").textContent = err.message;
  }
}

/* ---------- the list on the page ---------- */

/* Other tabs show the same list. */
const imagesChannel = "BroadcastChannel" in window ? new BroadcastChannel("image-algorithms-images") : null;

async function listChanged() {
  imagesChannel?.postMessage("changed");
  await showUserImages();
}

/* Shows the list as known, then as it is now. */
async function showUserImages() {
  buildUserImages();
  const mine = ++userImages.reading;
  try {
    const list = await listUserImages();
    if (mine !== userImages.reading) return;
    userImages.list = list;
  } catch (err) {
    console.warn(err);  // the demo images are enough to go on
  }
  buildUserImages();
  if ($("images-dialog").open) buildImagesDialog();
}

function buildUserImages() {
  for (const [name, ui] of Object.entries(inputUi)) {
    const focused = ui.images.contains(document.activeElement) && document.activeElement.dataset.key;
    const place = ui.images.scrollLeft;
    for (const old of ui.images.querySelectorAll(".mine")) old.remove();
    ui.images.append(...userImages.list.map(({ key, name: title, thumb, missing }) => {
      const label = missing ? t(`${title} (not available)`) : title;
      const button = el("button", { type: "button", className: "demo mine", title: label, ariaLabel: label },
        thumb ? el("img", { src: thumb, alt: "" }) : icon(IMAGE_ICON), el("span", { textContent: title }));
      button.classList.toggle("missing", missing);
      button.dataset.key = key;
      button.onclick = () => openUserImage(name, key);
      return button;
    }));
    ui.edit.hidden = !userImages.list.length;
    ui.images.scrollLeft = place;
    markChosen(name);
    if (focused) [...ui.images.children].find((b) => b.dataset.key === focused)?.focus({ preventScroll: true });
  }
}

/* One image of each input can be reached with Tab, the others with the arrow keys. */
function markChosen(name) {
  const { images } = inputUi[name];
  const { id, key } = state.images[name];
  const tiles = [...images.children];
  const chosen = tiles.find((b) => (key ? b.dataset.key === key : b.dataset.id === id));
  for (const b of tiles) {
    b.setAttribute("aria-pressed", b === chosen);
    b.tabIndex = b === (chosen || tiles[0]) ? 0 : -1;
  }
  const shown = chosen?.dataset.key || chosen?.dataset.id;
  if (images.dataset.shown !== shown) scrollToChosen(images);
}

/* Brings the chosen image into view. Not while the list is hidden; app.js calls it again then. */
function scrollToChosen(images) {
  const chosen = images.querySelector("[aria-pressed='true']");
  if (!chosen || !images.clientWidth) return;
  images.dataset.shown = chosen.dataset.key || chosen.dataset.id;
  const before = chosen.offsetLeft - images.scrollLeft;
  if (before < 0 || before + chosen.offsetWidth > images.clientWidth) {
    images.scrollLeft = chosen.offsetLeft - (images.clientWidth - chosen.offsetWidth) / 2;
  }
}

/* The wheel and the arrow keys move sideways. */
function setupImages(images) {
  images.addEventListener("wheel", (e) => {
    if (e.ctrlKey || images.scrollWidth <= images.clientWidth || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    e.preventDefault();
    images.scrollLeft += e.deltaY * (e.deltaMode === 1 ? 33 : 1);
  }, { passive: false });
  images.onkeydown = (e) => {
    const tiles = [...images.children];
    const at = tiles.indexOf(document.activeElement);
    const to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: tiles.length - 1 }[e.key];
    if (to === undefined || at < 0 || e.ctrlKey || e.altKey || e.metaKey) return;
    e.preventDefault();
    if (!tiles[to]) return;
    tiles[at].tabIndex = -1;
    tiles[to].tabIndex = 0;
    tiles[to].focus();
  };
}

function editButton() {
  const label = t("Edit your images");
  const button = el("button", { type: "button", className: "edit", hidden: true, title: label, ariaLabel: label }, icon(EDIT_ICON));
  button.onclick = () => {
    $("images-message").textContent = "";
    buildImagesDialog();
    $("images-dialog").showModal();
  };
  return button;
}

function describeUserImage({ kind, path, session }) {
  if (session) return t("Only until this page is closed");
  return { path, handle: t("Reference to your file, no copy"), copy: t("Copy kept in this browser"), restored: t("Copy from a backup") }[kind];
}

function buildImagesDialog() {
  const { list } = userImages;
  $("images-list").replaceChildren(...list.map((entry) => {
    const { key, name, thumb, missing } = entry;
    const remove = el("button", { type: "button", textContent: t("Remove"), ariaLabel: t(`Remove ${name}`) });
    remove.onclick = async () => {
      if (!remove.classList.contains("sure")) {  // the first press only asks
        remove.classList.add("sure");
        remove.textContent = t("Sure?");
        remove.ariaLabel = t(`Really remove ${name}?`);
        return;
      }
      $("images-close").focus();
      try {
        await removeUserImage(key);
      } catch (err) {
        $("images-message").textContent = err.message;
      }
    };
    remove.onblur = () => {
      remove.classList.remove("sure");
      remove.textContent = t("Remove");
      remove.ariaLabel = t(`Remove ${name}`);
    };
    const about = el("div", {}, el("strong", { textContent: name }), el("span", { textContent: describeUserImage(entry) }));
    if (missing) about.append(el("em", { textContent: t("Not available now") }));
    return el("li", { className: missing ? "missing" : "" }, thumb ? el("img", { src: thumb, alt: "" }) : icon(IMAGE_ICON), about, remove);
  }));
  if (!list.length) $("images-list").replaceChildren(el("li", { textContent: t("You have not added any images yet.") }));
}

let noteTimer = 0;
/* A short message that goes away by itself. */
function tell(text) {
  clearTimeout(noteTimer);
  $("image-note").textContent = text;
  noteTimer = setTimeout(() => { $("image-note").textContent = ""; }, 8000);
}

function closeImageDialogs() {
  $("files-dialog").close();
  $("images-dialog").close();
  $("image-note").textContent = "";
}

function setupUserImages() {
  onThisComputer();  // known before the first press: some browsers open a file window only right after it
  for (const dialog of [$("files-dialog"), $("images-dialog")]) {
    dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };  // beside it
  }
  $("files-close").onclick = () => $("files-dialog").close();
  $("files-dialog").onclose = () => { userImages.folder++; };
  $("files-browser").onclick = chooseWithBrowser;
  $("images-close").onclick = () => $("images-dialog").close();
  $("image-note").onclick = () => { $("image-note").textContent = ""; };
  if (imagesChannel) imagesChannel.onmessage = showUserImages;
}
