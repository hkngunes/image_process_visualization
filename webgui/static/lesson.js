"use strict";

/* The lessons, one page over the whole screen: #canny/lesson/intro. Their texts
   are in webgui/lessons, with all languages in one file. */
const LEVELS = { intro: "Intro", advanced: "Advanced", professional: "Professional" };
const LEVEL_KEY = "image-algorithms/lesson-level";
const lesson = { shown: "", notes: "" };  // shown: "canny/intro", notes: where its notes are stored

function stored(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function store(key, value) {
  try {
    if (value) localStorage.setItem(key, value);
    else localStorage.removeItem(key);
    return true;
  } catch { return false; }
}

const levelName = (level) => ({ intro: t("Intro"), advanced: t("Advanced"), professional: t("Professional") })[level];
const currentLevel = (level) => [level, stored(LEVEL_KEY)].find((l) => Object.hasOwn(LEVELS, l ?? "")) || "intro";
const inLanguage = (both) => both.split(" | ")[language === "tr" ? 1 : 0] ?? both;

/* Leaves the texts of one language. */
function translateLesson(article) {
  for (const node of article.querySelectorAll("[lang]")) {
    if (node.getAttribute("lang") !== language) node.remove();
  }
  for (const name of ["alt", "aria-label", "data-label"]) {
    for (const node of article.querySelectorAll(`[${name}]`)) node.setAttribute(name, inLanguage(node.getAttribute(name)));
  }
}

/* Two pictures on top of each other, with a line to drag. */
function buildCompare(figure) {
  const [before, after] = figure.querySelectorAll("img");
  const range = el("input", { type: "range", min: 0, max: 100, value: 50, ariaLabel: t("Compare the pictures") });
  const box = el("div", { className: "pictures" }, before, after, range);
  const cut = () => box.style.setProperty("--cut", `${range.value}%`);
  range.oninput = cut;
  cut();
  figure.prepend(box);
}

/* One of several pictures, chosen with a slider. */
function buildSlides(figure) {
  const images = [...figure.querySelectorAll("img")];
  const range = el("input", { type: "range", min: 0, max: images.length - 1, value: 0, ariaLabel: t("Choose a picture") });
  const label = el("output");
  const show = () => {
    images.forEach((img, i) => { img.classList.toggle("shown", i === range.valueAsNumber); });
    label.textContent = range.ariaValueText = images[range.valueAsNumber].dataset.label;
  };
  for (const img of images) img.loading = "eager";  // hidden ones would load only when chosen
  range.oninput = show;
  show();
  figure.prepend(el("div", { className: "pictures" }, ...images), el("div", { className: "chooser" }, range, label));
}

function shadePixels(table) {
  for (const cell of table.querySelectorAll("td")) {
    const value = Number(cell.textContent);
    if (!cell.textContent.trim() || Number.isNaN(value)) continue;
    cell.style.background = `rgb(${value} ${value} ${value})`;
    cell.style.color = value > 127 ? "#111" : value > 117 ? "#000" : "#eee";
  }
}

function buildLesson(article) {
  translateLesson(article);
  article.querySelectorAll(".compare").forEach(buildCompare);
  article.querySelectorAll(".slides").forEach(buildSlides);
  article.querySelectorAll("table.pixels").forEach(shadePixels);
  const sections = [...article.querySelectorAll("section")];
  const minutes = Math.max(1, Math.round(article.textContent.split(/\s+/).length / 180));
  article.querySelector(".lead").after(el("p", { className: "facts", textContent: t(`${sections.length} chapters, about ${minutes} min`) }));
  $("lesson-contents").replaceChildren(...sections.map((section, i) => {
    const title = section.querySelector("h2");
    title.before(el("span", { className: "number", textContent: i + 1 }));
    const b = el("button", { type: "button", textContent: title.textContent });
    b.onclick = () => section.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    return b;
  }));
}

/* How far the reader is: the line at the top and the chapter in the contents. */
function showProgress() {
  const page = $("lesson");
  const length = $("lesson-text").offsetHeight + $("lesson-text").offsetTop - page.clientHeight;
  $("lesson-progress").style.scale = `${Math.min(1, Math.max(0, page.scrollTop / Math.max(1, length)))} 1`;
  const middle = page.getBoundingClientRect().top + page.clientHeight * .4;
  const sections = [...$("lesson-text").querySelectorAll("section")];
  const now = sections.findLastIndex((s) => s.getBoundingClientRect().top < middle);
  [...$("lesson-contents").children].forEach((b, i) => {
    if (i === now) b.setAttribute("aria-current", "true");
    else b.removeAttribute("aria-current");
  });
}

/* ---------- notes ----------
   Under each lesson like comments: [{text, time}], the newest first. What is
   typed but not saved yet is kept as well, under its own key. */
const draftKey = () => `${lesson.notes}/draft`;

function readNotes() {
  const saved = stored(lesson.notes);
  if (!saved) return [];
  try {
    const list = JSON.parse(saved);
    if (Array.isArray(list)) return list.filter((note) => note && typeof note.text === "string");
  } catch { /* not a list */ }
  return [{ text: saved, time: null }];  // from when a lesson had one text without a date
}

const writeNotes = (list) => store(lesson.notes, list.length ? JSON.stringify(list) : "");

function openNotes(key) {
  lesson.notes = key;
  $("notes").value = stored(draftKey()) || "";
  $("notes-save").disabled = !$("notes").value.trim();
  $("notes-status").textContent = "";
  showNotes();
}

function showNotes() {
  $("notes-list").replaceChildren(...readNotes().map((note, i) => {
    const date = note.time ? new Date(note.time) : null;
    const when = date ? el("time", {
      dateTime: date.toISOString(), textContent: date.toLocaleString(language, { dateStyle: "long", timeStyle: "short" }),
    }) : el("span", { textContent: t("Earlier note") });
    return el("li", {}, el("div", { className: "note-top" }, when, deleteButton(i, note)), el("p", { textContent: note.text }));
  }));
}

/* The first press only asks. */
function deleteButton(i, note) {
  const button = el("button", { type: "button", className: "trash" });
  const ask = (sure) => {
    button.classList.toggle("sure", sure);
    button.title = button.ariaLabel = sure ? t("Really delete this note?") : t("Delete this note");
    if (sure) button.append(t("Sure?"));
    else button.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3.5 5.5h13M8 5.5V3h4v2.5M5 5.5l.8 11.5h8.4L15 5.5M8.3 8.5v5.5M11.7 8.5v5.5"/></svg>';
  };
  ask(false);
  button.onblur = () => ask(false);
  button.onclick = () => {
    if (!button.classList.contains("sure")) {
      ask(true);
      setTimeout(ask, 4000, false);  // not every browser gives a pressed button the focus
      return;
    }
    const list = readNotes();
    const at = list[i]?.text === note.text && list[i].time === note.time ? i
      : list.findIndex((n) => n.text === note.text && n.time === note.time);  // changed in another tab
    const done = at < 0 || writeNotes(list.toSpliced(at, 1));
    $("notes-status").textContent = done ? t("Note deleted") : t("This browser does not allow saving, or its storage is full.");
    showNotes();
    $("notes-list").focus({ preventScroll: true });
  };
  return button;
}

function saveNote(event) {
  event.preventDefault();
  const text = $("notes").value.trim();
  if (!text) return;
  if (!writeNotes([{ text, time: Date.now() }, ...readNotes()])) {
    $("notes-status").textContent = t("This browser does not allow saving, or its storage is full.");
    return;
  }
  $("notes").value = "";
  store(draftKey(), "");
  $("notes-save").disabled = true;
  $("notes-status").textContent = t("Saved on this device");
  showNotes();
}

function closeLesson() {
  lesson.shown = "";
  $("lesson").hidden = true;
  $("lesson-text").replaceChildren();
}

async function openLesson(alg, wanted) {
  const level = currentLevel(wanted);
  const shown = `${alg.slug}/${level}`;
  if (lesson.shown === shown) return;
  lesson.shown = shown;
  store(LEVEL_KEY, level);
  const page = $("lesson");
  page.dataset.level = level;
  page.hidden = false;
  $("lesson-level").value = level;
  $("lesson-name").textContent = ta(alg.lesson || alg.title);
  $("lesson-back").href = $("lesson-try").href = `#${alg.slug}`;
  const next = Object.keys(LEVELS)[Object.keys(LEVELS).indexOf(level) + 1];
  $("lesson-next").hidden = !next;
  if (next) $("lesson-next").textContent = t(`Next level: ${levelName(next)}`);
  $("lesson-next").onclick = () => showLevel(next);
  openNotes(`image-algorithms/notes/${alg.id}/${level}`);
  $("lesson-text").replaceChildren();
  $("lesson-contents").replaceChildren();
  page.scrollTop = 0;
  page.focus({ preventScroll: true });
  let content;
  try {
    const html = await (await request(`lessons/${alg.id}/${level}.html`)).text();
    content = new DOMParser().parseFromString(html, "text/html").querySelector("article");
  } catch (err) {
    content = el("p", { className: "lead", textContent: err.message });
  }
  if (lesson.shown !== shown) return;  // another one was opened meanwhile
  if (content.tagName === "ARTICLE") buildLesson(content);
  $("lesson-text").replaceChildren(content);
  showProgress();
}

/* Replaces the address, so that going back leaves the lesson. */
function showLevel(level) {
  location.replace(`#${lesson.shown.split("/")[0]}/lesson/${level}`);
}

function setupLesson() {
  $("lesson-level").onchange = () => showLevel($("lesson-level").value);
  $("lesson").addEventListener("scroll", showProgress, { passive: true });
  $("notes").oninput = () => {
    store(draftKey(), $("notes").value);
    $("notes-save").disabled = !$("notes").value.trim();
    $("notes-status").textContent = "";
  };
  $("notes-form").onsubmit = saveNote;
  $("notes").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) saveNote(e); };
}
