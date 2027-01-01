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
    cell.style.color = value > 127 ? "#111" : "#eee";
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

function showNotes(key) {
  lesson.notes = key;
  $("notes").value = stored(key) || "";
  $("notes-status").textContent = "";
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
  $("lesson-name").textContent = ta(alg.title);
  $("lesson-back").href = $("lesson-try").href = `#${alg.slug}`;
  const next = Object.keys(LEVELS)[Object.keys(LEVELS).indexOf(level) + 1];
  $("lesson-next").hidden = !next;
  if (next) $("lesson-next").textContent = t(`Next level: ${levelName(next)}`);
  $("lesson-next").onclick = () => showLevel(next);
  showNotes(`image-algorithms/notes/${alg.id}/${level}`);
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
    $("notes-status").textContent = store(lesson.notes, $("notes").value)
      ? t("Saved on this device") : t("This browser does not allow saving");
  };
}
