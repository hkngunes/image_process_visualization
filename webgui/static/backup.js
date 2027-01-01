"use strict";

/* Backups of the personal data: one zip file each (zip.js), with manifest.json
   and the user's images. They are kept in the app's folder by the server
   (webgui/backups.py), or else in this browser. Both use the same files. */

/* All that the app keeps in localStorage. Only these are saved and restored. */
const PERSONAL_KEYS = [
  /^image-algorithms\/(language|pseudocode-language|theme|lesson-level)$/,
  /^image-algorithms\/saved\/\w+$/,
  /^image-algorithms\/notes\/\w+\/(intro|advanced|professional)(\/draft)?$/,
];

/* Raise it when older versions of the app could not read new backups. */
const BACKUP_FORMAT = 1;
const BACKUP_LIMITS = {
  manifest: 40 * 2 ** 20, texts: 6e6, entries: 2000, images: 1000, image: 30 * 2 ** 20,
  allImages: 250 * 2 ** 20, automatic: 5,
};
const RESTORED_KEY = "image-algorithms/restored";  // in sessionStorage: the news after reloading
const backups = { busy: false };

/* ---------- personal data ---------- */

const isPersonal = (key) => key.length < 200 && PERSONAL_KEYS.some((pattern) => pattern.test(key));

function parsedList(text) {
  try {
    const list = JSON.parse(text);
    return Array.isArray(list) ? list : null;
  } catch { return null; }
}

/* The value as far as the app can use it, or null. */
function usableText(key, text) {
  const [, kind, , , draft] = key.split("/");
  if (kind === "language" || kind === "pseudocode-language") return Object.hasOwn(LANGUAGES, text) ? text : null;
  if (kind === "theme") return ["light", "dark", "system"].includes(text) ? text : null;
  if (kind === "lesson-level") return Object.hasOwn(LEVELS, text) ? text : null;
  if (draft) return text || null;
  let list = parsedList(text);
  if (kind === "saved") {
    list = (list || []).filter((s) => typeof s?.name === "string" && s.params && typeof s.params === "object")
      .map(({ name, params }) => ({
        name, params: Object.fromEntries(Object.entries(params).filter(([, v]) => ["string", "number", "boolean"].includes(typeof v))),
      }));
  } else {
    if (!list) return text || null;  // one text, from before notes were lists
    list = list.filter((note) => typeof note?.text === "string")
      .map((note) => ({ text: note.text, time: Number.isNaN(new Date(note.time).getTime()) || typeof note.time !== "number" ? null : note.time }));
  }
  return list.length ? JSON.stringify(list) : null;
}

const usableData = (data) => Object.fromEntries(Object.entries(data)
  .map(([key, text]) => [key, isPersonal(key) ? usableText(key, text) : null]).filter(([, text]) => text !== null));

const personalData = () => Object.fromEntries(Object.keys(localStorage).filter(isPersonal).map((key) => [key, localStorage.getItem(key)]));

function replacePersonalData(data) {
  for (const key of Object.keys(personalData())) localStorage.removeItem(key);
  for (const [key, text] of Object.entries(data)) localStorage.setItem(key, text);
}

function countData(data) {
  let notes = 0;
  let saved = 0;
  for (const [key, text] of Object.entries(data)) {
    const [, kind, , , draft] = key.split("/");
    if (kind === "saved") saved += parsedList(text).length;
    if (kind === "notes") notes += draft ? Number(Boolean(text.trim())) : parsedList(text)?.length ?? 1;
  }
  return { notes, saved };
}

/* ---------- making and reading ---------- */

const IMAGE_SIGNATURES = {
  "image/png": /^\x89PNG\r\n\x1a\n/,
  "image/jpeg": /^\xff\xd8\xff/,
  "image/webp": /^RIFF[^]{4}WEBP/,
  "image/gif": /^GIF8[79]a/,
  "image/bmp": /^BM/,
  "image/tiff": /^(II[*+]\0|MM\0[*+])/,
};

/* By the first bytes, since browsers cannot open every kind that the app can. */
async function imageType(blob) {
  const start = String.fromCharCode(...new Uint8Array(await blob.slice(0, 12).arrayBuffer()));
  return Object.keys(IMAGE_SIGNATURES).find((type) => IMAGE_SIGNATURES[type].test(start)) || null;
}

/* {blob, date, images, skipped}. skipped has the images that are not in it: [{name, reason}]. */
async function makeBackup() {
  const date = new Date();
  const data = usableData(personalData());
  const skipped = [];
  const files = [];
  // Reading may have to ask the user, which is only allowed shortly after a press. So that comes first.
  for (const image of await listUserImages()) {
    try {
      files.push({ image, file: await readUserImage(image.key) });
    } catch (err) {
      skipped.push({ name: image.name, reason: messageOf(err) });
    }
  }
  const entries = [];
  const images = [];
  let size = 0;
  for (const { image, file } of files) {
    const { key, name, kind } = image;
    try {
      if (!await imageType(file)) throw new Error(t("not an image"));
      if (file.size > BACKUP_LIMITS.image || size + file.size > BACKUP_LIMITS.allImages
        || images.length === BACKUP_LIMITS.images) throw new Error(t("too large for the backup"));
      const letters = new TextEncoder().encode([...cleanName(name)].slice(-80).join(""));
      const entry = { name: `images/${images.length + 1}_${new TextDecoder().decode(letters)}`.normalize("NFC"), blob: file, crc: await crcOf(file) };
      entries.push(entry);
      images.push({ key, name, kind, path: image.path ?? null, file: entry.name });
      size += file.size;
    } catch (err) {
      skipped.push({ name, reason: messageOf(err) });
    }
  }
  const manifest = new Blob([JSON.stringify({ app: "image-processes", format: BACKUP_FORMAT, version: pages.version, date, data, images }, null, 1)]);
  entries.unshift({ name: "manifest.json", blob: manifest, crc: await crcOf(manifest) });
  const blob = makeZip(entries, date);
  const checked = await readBackup(blob);  // a backup that could not be restored is worse than none
  return { blob, date, images: checked.images, skipped };
}

/* Checks all of a backup: {date, data, images, unusable}. Throws an Error with a text for the user. */
async function readBackup(blob) {
  const entries = await readZip(blob);
  let manifest;
  try {
    manifest = JSON.parse(await (await readZipEntry(entries.get("manifest.json"), BACKUP_LIMITS.manifest)).text());
  } catch { throw damagedZip(); }
  const check = (fine) => { if (!fine) throw damagedZip(); };
  const isObject = (value) => Boolean(value) && typeof value === "object" && !Array.isArray(value);
  const isText = (value, length) => typeof value === "string" && value.length <= length && !value.includes("\0");

  check(isObject(manifest) && manifest.app === "image-processes" && Number.isInteger(manifest.format) && manifest.format > 0);
  if (manifest.format > BACKUP_FORMAT) throw new Error(t("This backup was made by a newer version of the app. Update the app to load it."));
  const date = new Date(isText(manifest.date, 40) ? manifest.date : NaN);
  check(!Number.isNaN(date.getTime()) && isObject(manifest.data) && Array.isArray(manifest.images));

  const texts = Object.entries(manifest.data);
  check(texts.length <= BACKUP_LIMITS.entries && texts.every(([, text]) => typeof text === "string"));
  check(texts.reduce((sum, [key, text]) => sum + key.length + text.length, 0) <= BACKUP_LIMITS.texts);
  const data = usableData(manifest.data);

  check(manifest.images.length <= BACKUP_LIMITS.images);
  const images = [];
  const used = new Set();
  for (const image of manifest.images) {
    check(isObject(image) && isText(image.key, 5000) && isText(image.name, 1000) && image.name
      && ["path", "handle", "copy", "restored"].includes(image.kind) && (image.path === null || isText(image.path, 5000))
      && isText(image.file, 1000) && image.file.startsWith("images/") && !used.has(image.file));
    used.add(image.file);
    const content = await readZipEntry(entries.get(image.file.normalize("NFC")), BACKUP_LIMITS.image);
    const type = await imageType(content);
    check(type);
    const { key, name, kind, path } = image;
    images.push({ key, name, kind, path, file: content.slice(0, content.size, type) });
  }
  return { date, data, images, unusable: texts.length - Object.keys(data).length };
}

/* ---------- where they are kept ----------
   Each is {name, time, size, automatic}. */

const backupsOnServer = {
  list: () => getJson("api/backups"),
  add: (blob, automatic) => getJson(`api/backups${automatic ? "?automatic=1" : ""}`, { method: "POST", body: blob }),
  get: async (name) => (await request(`api/backups/${name}`)).blob(),
  remove: (name) => request(`api/backups/${name}`, { method: "DELETE" }),
};

function inBackupDatabase(mode, work) {
  return new Promise((resolve, reject) => {
    const opening = indexedDB.open("image-algorithms-backups", 1);
    opening.onupgradeneeded = () => opening.result.createObjectStore("backups", { keyPath: "name", autoIncrement: true });
    opening.onerror = () => reject(opening.error);
    opening.onsuccess = () => {
      const database = opening.result;
      try {
        const change = database.transaction("backups", mode);
        const asked = work(change.objectStore("backups"));
        change.oncomplete = () => { database.close(); resolve(asked.result); };
        change.onabort = () => { database.close(); reject(change.error || asked.error); };
      } catch (err) {
        database.close();
        reject(err);
      }
    };
  });
}

const backupsInBrowser = {
  async list() {
    const all = await inBackupDatabase("readonly", (store) => store.getAll());
    return { backups: all.reverse().map(({ blob, ...about }) => ({ ...about, size: blob.size })) };
  },
  async add(blob, automatic) {
    navigator.storage?.persist?.().catch(() => {});  // ask the browser not to clear it when space is short
    const time = Date.now();
    const name = await inBackupDatabase("readwrite", (store) => store.add({ time, automatic, blob }));
    return { name, time, size: blob.size, automatic };
  },
  async get(name) {
    const found = await inBackupDatabase("readonly", (store) => store.get(name));
    if (!found) throw new Error(t("This backup is no longer there."));
    return found.blob;
  },
  remove: (name) => inBackupDatabase("readwrite", (store) => store.delete(name)),
};

const backupStore = async () => (await onThisComputer() ? backupsOnServer : backupsInBrowser);

/* Removes old automatic backups, but not the one being restored. */
async function removeOldBackups(store, keep) {
  const old = (await store.list()).backups.filter((b) => b.automatic).slice(BACKUP_LIMITS.automatic);
  for (const { name } of old) {
    if (name !== keep) await store.remove(name);
  }
}

/* ---------- restoring ---------- */

/* Puts a checked backup in place of the current data. before is the backup of
   the current data, for the case that something fails. Returns the names of
   the images that could not be restored. */
async function applyBackup(backup, before) {
  const texts = personalData();
  const keys = async () => JSON.stringify((await listUserImages()).map(({ key }) => key));
  const list = await keys();
  try {
    try {
      replacePersonalData(backup.data);
    } catch { throw new Error(t("The notes and saved parameters do not fit into this browser.")); }
    return await restoreUserImages(backup.images);
  } catch (err) {
    let back = false;
    try {
      replacePersonalData(texts);
      back = await keys() === list || (await restoreUserImages(before.images)).length === 0;
    } catch (second) { console.error(second); }
    console.error(err);
    throw new Error(back ? t(`Nothing was changed, because restoring failed: ${messageOf(err)}`)
      : t("Restoring failed, and not everything could be put back. Your data from before is in the newest automatic backup."));
  }
}

/* ---------- the dialog ---------- */

/* Errors made for the user have a text already. Those of the browser do not. */
function messageOf(err) {
  if (err?.name === "QuotaExceededError") return t("There is not enough storage space in this browser. Delete old backups and try again.");
  if (err?.constructor === Error) return err.message;
  console.error(err);
  return err?.name === "NotReadableError" || err?.name === "NotFoundError" ? t("The file could not be read.")
    : t("Something went wrong. This browser may not allow keeping data.");
}

const backupDate = (time) => new Date(time).toLocaleString(language, { dateStyle: "long", timeStyle: "short" });
const backupSize = (bytes) => `${(bytes / 2 ** 20).toLocaleString(language, { maximumFractionDigits: 1, minimumFractionDigits: 1 })} MB`;
const sizeOrLess = (bytes) => (bytes < 2 ** 20 / 10 ? `${Math.ceil(bytes / 1024).toLocaleString(language)} KB` : backupSize(bytes));

function backupButton(text, press, label = text) {
  const button = el("button", { type: "button", textContent: text, ariaLabel: label });
  button.onclick = press;
  return button;
}

function showBackupView(title, content, actions, status = "") {
  $("backup-title").textContent = title;
  $("backup-body").replaceChildren(...content);
  $("backup-actions").replaceChildren(...actions);
  $("backup-status").textContent = status;
  if (!$("backup-dialog").open) $("backup-dialog").showModal();
  $("backup-title").focus();
}

/* Does one thing at a time, and shows that. work ends by showing a view. */
async function whileBusy(status, work, otherwise) {
  if (backups.busy) return;
  backups.busy = true;
  $("backup-dialog").setAttribute("aria-busy", "true");
  $("backup-status").textContent = status;
  for (const button of $("backup-dialog").querySelectorAll("button")) button.disabled = true;
  try {
    await work();
  } catch (err) {
    await otherwise(messageOf(err));
  } finally {
    backups.busy = false;
    $("backup-dialog").removeAttribute("aria-busy");
  }
}

const closeBackupButton = () => backupButton(t("Close"), () => $("backup-dialog").close());
const namesList = (names) => el("ul", { className: "backup-names" }, ...names.map((name) => el("li", { textContent: name })));
const skippedList = (skipped) => namesList(skipped.map(({ name, reason }) => `${name}: ${reason}`));

function saveBackupFile(blob, time) {
  const local = new Date(time - new Date(time).getTimezoneOffset() * 60000).toISOString().slice(0, 16).replace(/[T:]/g, "-");
  const url = URL.createObjectURL(blob);
  el("a", { href: url, download: `image-processes-${local}.zip` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 600000);  // the browser may still be reading it
}

function backUp() {
  if (backups.busy) return;
  const title = t("Back up my personal data");
  showBackupView(title, [], []);
  whileBusy(t("Backing up..."), async () => {
    const made = await makeBackup();
    let problem = "";
    try {
      await (await backupStore()).add(made.blob, false);
    } catch (err) {
      problem = messageOf(err);  // it can still be saved as a file
    }
    const { notes, saved } = countData(usableData(personalData()));
    showBackupView(problem ? t("The backup could not be kept here") : t("Backed up"), [
      el("p", { textContent: problem ? t("You can still save it as a file.")
        : t(`Notes: ${notes}, saved parameters: ${saved}, images: ${made.images.length}. Size: ${sizeOrLess(made.blob.size)}.`) }),
      ...(made.skipped.length ? [el("p", { textContent: t("These images are not in the backup:") }), skippedList(made.skipped)] : []),
    ], [backupButton(t("Save as a file"), () => saveBackupFile(made.blob, made.date.getTime())), closeBackupButton()], problem);
  }, (message) => showBackupView(title, [], [closeBackupButton()], message));
}

/* status: what to tell about the last press */
async function showBackups(status = "") {
  const title = t("Load my personal data");
  const actions = [backupButton(t("Load from a file"), () => $("backup-file").click()), closeBackupButton()];
  try {
    const store = await backupStore();
    const { backups: list, folder } = await store.list();
    showBackupView(title, [
      ...(list.length ? [el("ul", { className: "backup-list" }, ...list.map((b) => backupRow(store, b)))]
        : [el("p", { textContent: t("There are no backups here yet.") })]),
      ...(folder && list.length ? [el("p", { textContent: t(`Folder: ${folder}`) })] : []),
    ], actions, status);
  } catch (err) {
    showBackupView(title, [], actions, status || messageOf(err));
  }
}

function backupRow(store, { name, time, size, automatic }) {
  const when = backupDate(time);
  const remove = backupButton(t("Delete"), () => {
    if (!remove.classList.contains("sure")) {  // the first press only asks
      remove.classList.add("sure");
      remove.textContent = t("Sure?");
      remove.ariaLabel = t(`Really delete ${when}?`);
      return;
    }
    whileBusy(t("Deleting..."), async () => {
      await store.remove(name);
      await showBackups(t("Backup deleted"));
    }, showBackups);
  }, t(`Delete ${when}`));
  remove.onblur = () => {
    remove.classList.remove("sure");
    remove.textContent = t("Delete");
    remove.ariaLabel = t(`Delete ${when}`);
  };
  const row = el("li", {},
    el("strong", { textContent: when }),
    el("span", { textContent: automatic ? t(`${sizeOrLess(size)}, automatic`) : sizeOrLess(size) }),
    el("div", {},
      backupButton(t("Restore"), () => openBackup(() => store.get(name), name), t(`Restore ${when}`)),
      backupButton(t("Save as a file"), () => whileBusy(t("Reading the backup..."), async () => {
        saveBackupFile(await store.get(name), time);
        await showBackups();
      }, showBackups), t(`Save ${when} as a file`)),
      remove));
  return row;
}

const openBackup = (getFile, name) => whileBusy(t("Reading the backup..."), async () => {
  const backup = await readBackup(await getFile());
  const now = { ...countData(usableData(personalData())), images: (await listUserImages()).length };
  const then = { ...countData(backup.data), images: backup.images.length };
  const row = (label, key) => el("tr", {}, el("th", { scope: "row", textContent: label }),
    el("td", { textContent: now[key] }), el("td", { textContent: then[key] }));
  showBackupView(t("Replace your current data?"), [
    el("p", { textContent: t(`Everything here is replaced by the backup of ${backupDate(backup.date)}, also the settings. Your current data is backed up first.`) }),
    el("table", {},
      el("tr", {}, el("td"), el("th", { scope: "col", textContent: t("Now") }), el("th", { scope: "col", textContent: t("Backup") })),
      row(t("Notes"), "notes"), row(t("Saved parameters"), "saved"), row(t("Images"), "images")),
    ...(backup.unusable ? [el("p", { textContent: t(`Entries that this app cannot use, and leaves out: ${backup.unusable}`) })] : []),
  ], [backupButton(t("Cancel"), () => showBackups()), backupButton(t("Replace"), () => restoreBackup(backup, name))]);
}, showBackups);

const restoreBackup = (backup, name) => whileBusy(t("Backing up your current data..."), async () => {
  const before = await makeBackup();
  if (!before.skipped.length) return finishRestoring(backup, name, before);
  showBackupView(t("Some images would be lost"), [
    el("p", { textContent: t("These current images cannot be included in the automatic backup, so you could not get them back:") }), skippedList(before.skipped),
  ], [
    backupButton(t("Cancel"), () => showBackups()),
    backupButton(t("Replace anyway"), () => whileBusy(t("Backing up your current data..."), () => finishRestoring(backup, name, before), showBackups)),
  ]);
}, showBackups);

async function finishRestoring(backup, name, before) {
  const store = await backupStore();
  try {
    await store.add(before.blob, true);
  } catch (err) {
    throw new Error(t(`Nothing was changed, because your current data could not be backed up: ${messageOf(err)}`));
  }
  await removeOldBackups(store, name).catch((err) => console.warn(err));  // next time then
  $("backup-status").textContent = t("Restoring...");
  tellAfterReload({ done: false, failed: [] });
  try {
    const failed = await applyBackup(backup, before);
    tellAfterReload({ done: true, failed });
  } catch (err) {
    tellAfterReload(null);
    throw err;
  }
  location.reload();
  await new Promise(() => {});  // stays busy until then
}

function tellAfterReload(news) {
  try {
    if (news) sessionStorage.setItem(RESTORED_KEY, JSON.stringify(news));
    else sessionStorage.removeItem(RESTORED_KEY);
  } catch { /* the data is restored anyway */ }
}

function showNews() {
  let news = null;
  try { news = JSON.parse(sessionStorage.getItem(RESTORED_KEY)); } catch { /* none */ }
  if (!news) return;
  tellAfterReload(null);
  if (!news.done) {
    showBackupView(t("Restoring was interrupted"), [
      el("p", { textContent: t("Your data may be incomplete. What you had before is in the newest automatic backup.") }),
    ], [backupButton(t("Load my personal data"), () => showBackups()), closeBackupButton()]);
  } else {
    showBackupView(t("Your data is restored"), [
      ...(news.failed.length ? [el("p", { textContent: t("These images could not be restored:") }), namesList(news.failed)] : []),
      el("p", { textContent: t("What you had before is in the newest automatic backup.") }),
    ], [closeBackupButton()]);
  }
}

function setupBackup() {
  const dialog = $("backup-dialog");
  const file = $("backup-file");
  $("backup-make").onclick = backUp;
  $("backup-load").onclick = () => { if (!backups.busy) showBackups(); };
  onThisComputer().then((here) => {
    $("backup-here").hidden = !here;
    $("backup-in-browser").hidden = here;
  });
  file.onchange = () => {
    const [chosen] = file.files;
    file.value = "";  // lets the same file be picked again
    if (chosen) openBackup(() => chosen, null);
  };
  dialog.onclick = (e) => { if (e.target === dialog && !backups.busy) dialog.close(); };  // beside it
  dialog.oncancel = (e) => { if (e.target === dialog && backups.busy) e.preventDefault(); };
  dialog.onclose = () => { if (backups.busy) dialog.showModal(); };  // some browsers close it nevertheless
  addEventListener("hashchange", () => { if (!backups.busy) dialog.close(); });
  // Escape closes only the dialog, not the settings below it.
  addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || !dialog.open) return;
    e.stopPropagation();
    if (backups.busy) e.preventDefault();
  }, true);
  showNews();
}
