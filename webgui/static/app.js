"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  alg: null,        // description of the current algorithm
  images: {},       // input name -> {id, width, height, title, src}
  uploadTo: null,   // input the file dialog was opened for
  params: {},
  tracking: false,
  visit: 0,         // counts page changes, to drop answers for an earlier page
};
/* Same condition as in style.css. */
const phone = matchMedia("(max-width: 860px), (max-height: 500px)");
const track = {
  key: "",          // inputs the current trace belongs to
  trace: null,      // {lines, depths, returns}, and steps: those of the real run, for the pseudocode
  sheet: "pseudo",  // the open file: "pseudo" or "code". Its rows, breakpoints... are copied here
  sheets: null,     // all files: name -> {rows, assigns, breakpoints, trace}
  step: 0,
  breakpoints: new Set(),
  rows: [],
  assigns: {},      // line -> variables that line sets
  shown: null,      // {query, step} the variables on screen belong to
  previous: null,   // last shown variables, to mark what changed
};

const inputUi = {};  // input name -> its panel elements

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function request(url, options, again = false) {
  let res;
  try {
    res = await callBackend(url, options);
  } catch (err) {
    if (PYTHON_IN_BROWSER) throw err;
    throw Object.assign(new Error(t("Cannot reach the server. Is python -m webgui still running?")), { offline: true });
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    if (!again && body.error?.startsWith("This image is no longer available") && await sendAgain(url)) {
      return request(url, options, true);
    }
    const text = body.error ? ta(body.error) : t(`Request failed (${res.status})`);
    throw Object.assign(new Error(text), { status: res.status });
  }
  return res;
}
const getJson = async (url, options) => (await request(url, options)).json();

/* Run one refresh at a time. Changes made meanwhile are merged into a single
   follow-up, so dragging a slider never builds a queue. */
let refreshing = false;
let dirty = false;
async function refresh() {
  dirty = true;
  if (refreshing) return;
  refreshing = true;
  while (dirty && state.alg) {
    await null;  // lets the caller finish its changes first
    dirty = false;
    try {
      await (!state.tracking ? refreshOutput() : inLab() ? refreshStages() : refreshTracker());
      $("error").textContent = "";
    } catch (err) {
      $("error").textContent = err.message;
    }
  }
  refreshing = false;
}

const inputQuery = () => (inLab() ? labQuery() : new URLSearchParams({
  ...Object.fromEntries(Object.entries(state.images).map(([name, image]) => [name, image.id])),
  ...state.params,
}).toString());

/* ---------- images ---------- */

let outputUrl = null;
async function refreshOutput() {
  const image = state.images.image;
  const visit = state.visit;
  const res = await request(`api/${state.alg.id}/run?${inputQuery()}`);
  const blob = await res.blob();
  if (state.tracking || visit !== state.visit) return;
  if (outputUrl) URL.revokeObjectURL(outputUrl);
  outputUrl = URL.createObjectURL(blob);
  $("save-image").disabled = false;
  $("output-image").src = outputUrl;
  $("output-note").textContent = t(`Computed in ${res.headers.get("X-Compute-Ms")} ms`);
  showTile(null, image);
}

function showTile(tile, image) {
  const svg = $("output-overlay");
  const rect = svg.firstElementChild;
  svg.setAttribute("viewBox", `0 0 ${image.width} ${image.height}`);
  rect.toggleAttribute("hidden", !tile);
  if (tile) ["x", "y", "width", "height"].forEach((k, n) => rect.setAttribute(k, tile[n]));
}

/* What belongs to one image the algorithm needs: its panel, and the pictures to choose from. */
function makeInput(input) {
  const { histograms } = state.alg;
  const label = ta(input.label);
  const ui = {
    title: el("h2", { textContent: label }),
    note: el("span", { className: "note" }),
    upload: el("button", { type: "button", textContent: t("Upload image") }),
    edit: editButton(),
    turn: 0,  // counts chosen images, to drop one that took too long to open
    img: el("img", { alt: t(`${label} image`) }),
    hist: el("div", { className: "hist", hidden: !histograms }),
  };
  ui.upload.onclick = () => chooseImage(input.name);
  ui.img.onload = () => {
    ui.shares = histograms ? brightnessShares(ui.img) : null;
    showHistogram(ui.hist, ui.shares);
    if (input.name === "target") showOutputHistogram();
  };
  const demos = input.demos.map((demo) => {
    const b = el("button", { type: "button", className: "demo", title: ta(demo.title), ariaLabel: ta(demo.title) },
      el("img", { src: demo.thumb, alt: "" }), el("span", { textContent: ta(demo.title) }));
    b.dataset.id = demo.id;
    b.onclick = () => setImage(input.name, demo);
    return b;
  });
  ui.images = el("div", { className: "images" }, ...demos);
  setupImages(ui.images);
  ui.tools = el("div", { className: "tools" }, ui.edit, ui.upload);
  ui.picker = el("div", { className: "picker" });
  ui.picker.setAttribute("role", "group");
  ui.picker.ariaLabel = t(`${label} image`);
  ui.picker.append(el("span", { className: "label", textContent: label }), ui.images);
  ui.bar = el("div", { className: "bar" }, ui.title, ui.note, ui.tools);
  ui.picker.dataset.input = input.name;
  ui.panel = el("section", { className: "panel input", ariaLabel: label },
    ui.bar, el("div", { className: "stage" }, ui.img), ui.hist, ui.picker);
  ui.panel.dataset.input = input.name;
  return ui;
}

/* One panel per image, placed before the output. */
function buildInputs() {
  const { inputs, histograms } = state.alg;
  $("workspace").style.setProperty("--pictures", inputs.length + 1);
  $("workspace").classList.toggle("several", inputs.length > 1);
  $("output-hist").hidden = !histograms;
  const output = document.querySelector(".output");
  $("picture-tabs").replaceChildren(...[...inputs, { name: "output", label: "" }].map((picture) => {
    const tab = el("button", { type: "button", textContent: picture.label ? ta(picture.label) : t("Output") });
    tab.setAttribute("role", "tab");
    tab.dataset.picture = picture.name;
    tab.onclick = () => showPicture(picture.name);
    return tab;
  }));
  for (const input of inputs) {
    const ui = inputUi[input.name] = makeInput(input);
    output.before(ui.panel);
  }
  showUserImages();
  showPicture("output");
}

/* ---------- phone layout ---------- */

function selectTab(tabs, isSelected) {
  for (const tab of tabs.children) tab.setAttribute("aria-selected", isSelected(tab));
}

/* A phone shows one picture at a time. Zoom is shared, so switching between
   input and output compares the same spot. */
function showPicture(name) {
  for (const [key, ui] of Object.entries(inputUi)) {
    ui.panel.classList.toggle("chosen", key === name);
    ui.picker.classList.toggle("chosen", key === (name === "output" ? "image" : name));
    scrollToChosen(ui.images);
  }
  document.querySelector(".output").classList.toggle("chosen", name === "output");
  selectTab($("picture-tabs"), (tab) => tab.dataset.picture === name);
  if (state.images.image) applyZoom();
}

function showPane(name) {
  $("workspace").dataset.pane = name;
  selectTab($("pane-tabs"), (tab) => tab.dataset.pane === name);
  if (track.trace) showPosition();  // the code cannot scroll while hidden
  for (const ui of Object.values(inputUi)) scrollToChosen(ui.images);
}

/* Puts the shared parts where the current layout needs them. */
function arrange() {
  const small = phone.matches;
  const on = state.tracking;
  const tracker = document.querySelector(".tracker");
  $("tracker-toggle").textContent = on ? t("Close tracker") : t("Tracker");
  $("tracker-pickers").hidden = !on || small;
  for (const ui of Object.values(inputUi)) {
    if (ui.inStep) continue;  // it stays in the settings of its step
    (small ? $("phone-pickers") : on ? $("tracker-pickers") : ui.panel).append(ui.picker);
    (small || on ? ui.picker : ui.bar).append(ui.tools);
    ui.upload.textContent = small || on ? t("Upload") : t("Upload image");
    scrollToChosen(ui.images);
  }
  if (small) {
    $("step-bar").append($("timeline"), document.querySelector(".steps"));
    $("phone-views").append($("panels"));
    document.body.append($("popup"), $("error"));
  } else {
    $("sheets").before(document.querySelector(".steps"), $("timeline"));
    $("output-hist").after($("panels"));
    tracker.append($("popup"));
    $("save").before($("error"));
  }
  $("save-image").hidden = on;  // the picture is only a step then
  $("zoom").hidden = !on && !small;
  if (state.images.image) (canZoom() ? applyZoom : resetZoom)();
}

function setImage(name, image) {
  const ui = inputUi[name];
  ui.turn++;
  state.images[name] = image;
  if (name === "image") resetZoom();
  ui.img.src = image.src;
  let note = `${image.file}, ${image.width} × ${image.height}`;
  if (image.original && image.original[0] !== image.width) {
    note += ` ${t(`(shrunk from ${image.original.join(" × ")})`)}`;
  }
  ui.note.textContent = note;
  markChosen(name);
  refresh();
}

/* Gives a file to Python. Returns an image for setImage(), and as picture what Python made of it. */
async function upload(file) {
  if (file.size > MAX_FILE_MB * 2 ** 20) throw new Error(ta(`Images can be up to ${MAX_FILE_MB} MB.`));
  const info = await getJson("api/images", { method: "POST", body: file });
  const picture = await (await request(`api/images/${info.id}`)).blob();
  return { ...info, file: file.name, sent: file, picture, src: URL.createObjectURL(picture) };
}

/* ---------- histograms ---------- */

const HIST_BINS = 128;

/* Share of the pixels in each brightness range. Large images are sampled. */
function brightnessShares(img) {
  const scale = Math.min(1, 480 / Math.max(img.naturalWidth, img.naturalHeight));
  const canvas = el("canvas", {
    width: Math.max(1, Math.round(img.naturalWidth * scale)),
    height: Math.max(1, Math.round(img.naturalHeight * scale)),
  });
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const shares = new Array(HIST_BINS).fill(0);
  const pixels = data.length / 4;
  for (let i = 0; i < data.length; i += 4) {
    const y = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
    shares[Math.floor(y * HIST_BINS / 256)] += 1 / pixels;
  }
  return shares;
}

function showHistogram(box, shares, outline) {
  if (!shares) return;
  const top = Math.max(...shares, ...(outline || []));
  const steps = (values) => values.map((v, i) => `V${1 - v / top}H${i + 1}`).join("");
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${HIST_BINS} 1`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const add = (cls, d) => {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("class", cls);
    path.setAttribute("d", d);
    svg.append(path);
  };
  add("bars", `M0 1${steps(shares)}V1z`);
  if (outline) add("line", `M0 1${steps(outline)}V1`);
  box.replaceChildren(svg, el("span", {}, t("Brightness"), ...(outline ? [el("i"), t("target")] : [])));
}

function showOutputHistogram() {
  const img = $("output-image");
  if (!state.alg?.histograms || !img.naturalWidth) return;
  showHistogram($("output-hist"), brightnessShares(img), inputUi.target?.shares);
}

/* ---------- zoom (tracker, and everywhere on a phone) ---------- */

/* x and y are the picture's top-left corner in units of the stage size, so
   the view survives window resizes. It is also kept from step to step. */
const zoom = { scale: 1, x: 0, y: 0 };
const MAX_ZOOM = 32;
const canZoom = () => state.tracking || phone.matches;

function applyZoom() {
  const { scale } = zoom;
  zoom.x = Math.min(0, Math.max(1 - scale, zoom.x));
  zoom.y = Math.min(0, Math.max(1 - scale, zoom.y));
  const stages = [...document.querySelectorAll(".stage")];
  for (const node of [$("output-overlay"), ...stages.map((s) => s.querySelector("img"))]) {
    Object.assign(node.style, scale === 1 ? { width: "", height: "", left: "", top: "" } : {
      width: `${scale * 100}%`, height: `${scale * 100}%`,
      left: `${zoom.x * 100}%`, top: `${zoom.y * 100}%`,
    });
  }
  const stage = stages.find((s) => s.offsetParent) || $("output-stage");
  const { width, height } = state.images.image;
  const pixelSize = scale * Math.min(stage.clientWidth / width, stage.clientHeight / height);
  for (const s of stages) {
    s.classList.toggle("zoomed", scale > 1);
    s.classList.toggle("pixels", pixelSize >= 4);
  }
  $("zoom-fit").textContent = `${Math.round(scale * 100)}%`;
  $("zoom-out").disabled = scale === 1;
  $("zoom-in").disabled = scale === MAX_ZOOM;
}

/* Scale while keeping the point (px, py) of the stage where it is. */
function zoomAt(factor, px = 0.5, py = 0.5) {
  const scale = Math.min(MAX_ZOOM, Math.max(1, zoom.scale * factor));
  const ratio = scale / zoom.scale;
  zoom.x = px - (px - zoom.x) * ratio;
  zoom.y = py - (py - zoom.y) * ratio;
  zoom.scale = scale;
  applyZoom();
}

function resetZoom() {
  Object.assign(zoom, { scale: 1, x: 0, y: 0 });
  applyZoom();
}

function setupZoom() {
  $("zoom-in").onclick = () => zoomAt(1.5);
  $("zoom-out").onclick = () => zoomAt(1 / 1.5);
  $("zoom-fit").onclick = resetZoom;
  const workspace = $("workspace");
  const stageOf = (e) => canZoom() && !e.target.closest("button") && e.target.closest(".stage");
  const place = (stage, x, y) => {
    const box = stage.getBoundingClientRect();
    return [(x - box.left) / box.width, (y - box.top) / box.height];
  };

  // Browsers report a touchpad pinch as a wheel event with ctrlKey set.
  workspace.addEventListener("wheel", (e) => {
    const stage = stageOf(e);
    if (!stage) return;
    e.preventDefault();  // otherwise the pinch zooms the whole page
    const pixels = e.deltaY * (e.deltaMode === 1 ? 33 : 1);
    const delta = Math.max(-100, Math.min(100, pixels));
    zoomAt(Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0025)), ...place(stage, e.clientX, e.clientY));
  }, { passive: false });

  workspace.addEventListener("dblclick", (e) => {
    const stage = stageOf(e);
    if (!stage) return;
    if (zoom.scale > 1) resetZoom();
    else zoomAt(3, ...place(stage, e.clientX, e.clientY));
  });

  // One finger or the mouse drags, two fingers pinch and drag.
  const fingers = new Map();
  const grip = () => {
    const [a, b = a] = [...fingers.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, spread: Math.hypot(a.x - b.x, a.y - b.y) };
  };
  workspace.addEventListener("pointerdown", (e) => {
    const stage = stageOf(e);
    if (!stage || e.button !== 0 || fingers.size === 2) return;
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    stage.setPointerCapture(e.pointerId);
    stage.classList.add("dragging");
  });
  workspace.addEventListener("pointermove", (e) => {
    if (!fingers.has(e.pointerId)) return;
    const stage = e.target.closest(".stage");
    const before = grip();
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const after = grip();
    zoom.x += (after.x - before.x) / stage.clientWidth;
    zoom.y += (after.y - before.y) / stage.clientHeight;
    const factor = before.spread > 0 && after.spread > 0 ? after.spread / before.spread : 1;
    zoomAt(factor, ...place(stage, after.x, after.y));
  });
  workspace.addEventListener("lostpointercapture", (e) => {
    fingers.delete(e.pointerId);
    if (!fingers.size) e.target.closest(".stage")?.classList.remove("dragging");
  });
}

/* ---------- parameters ---------- */

/* One parameter with its slider or list. set(value) is called for every change. */
function makeControl(p, initial, set) {
  if (p.options) {
    const select = el("select", { id: `p-${p.name}` },
      ...p.options.map(([value, name]) => el("option", { value, textContent: ta(name) })));
    select.value = initial;
    select.onchange = () => set(select.value);
    return el("div", { className: "control" },
      el("label", { htmlFor: select.id, textContent: ta(p.label) }), select,
      el("p", { textContent: ta(p.hint) }));
  }
  const limits = { min: p.min, max: p.max, step: p.step };
  const range = el("input", { type: "range", id: `p-${p.name}`, ...limits });
  const number = el("input", { type: "number", inputMode: "decimal", ariaLabel: t(`${ta(p.label)} value`), ...limits });
  let current = initial;
  const change = (value) => {
    current = range.value = value;
    set(value);
  };
  range.oninput = () => { number.value = range.value; change(range.valueAsNumber); };
  number.oninput = () => { if (number.value !== "" && number.validity.valid) change(number.valueAsNumber); };
  number.onchange = () => {  // out-of-range or empty: settle on a valid value
    range.value = Number.isNaN(number.valueAsNumber) ? current : number.valueAsNumber;
    number.value = range.value;
    change(range.valueAsNumber);
  };
  range.value = number.value = initial;
  return el("div", { className: "control" },
    el("label", { htmlFor: range.id, textContent: ta(p.label) }), number, range,
    el("p", { textContent: ta(p.hint) }));
}

function buildControls(values = {}) {
  if (inLab()) return buildChain(values.steps);
  $("controls").replaceChildren(...state.alg.params.map((p) => {
    state.params[p.name] = values[p.name] ?? p.default;
    return makeControl(p, state.params[p.name], (value) => { state.params[p.name] = value; refresh(); });
  }));
}

/* ---------- tracker ---------- */

/* Both files show the same run. Another file opens at the same moment of it. */
function openSheet(name) {
  const now = track.trace && (track.trace.steps?.[track.step] ?? track.step);  // step of the real run
  if (name !== track.sheet) {
    closePopup();
    track.previous = null;
  }
  track.sheet = name;
  selectTab($("sheets"), (tab) => tab.dataset.sheet === name);
  $("code").classList.toggle("wrap", name === "pseudo");
  if (!track.sheets) return;
  Object.assign(track, track.sheets[name]);
  $("code").replaceChildren(...track.rows);
  if (!track.trace) return;
  const { steps } = track.trace;
  track.step = steps ? Math.max(0, steps.findLastIndex((step) => step <= now)) : now;
  showPosition();
}

function setTracking(on) {
  state.tracking = on;
  if (on && !inLab()) openSheet("pseudo");
  closePopup();
  $("workspace").classList.toggle("tracking", on);
  document.querySelector(".tracker").hidden = !on;
  $("tracker-toggle").setAttribute("aria-pressed", on);
  $("output-title").textContent = on ? (inLab() ? t("Image at this stage") : t("Image at this step")) : t("Output");
  if (on) showPicture("output");
  else showPanels([]);
  arrange();
  resetZoom();
  $("output-note").textContent = "";
}

async function loadSource() {
  const visit = state.visit;
  const { pseudo, ...code } = await getJson(`api/${state.alg.id}/source?pseudo=${pseudoLanguage()}`);
  if (visit !== state.visit) return;
  track.sheets = { pseudo: makeSheet(pseudo), code: makeSheet(code) };
  openSheet(track.sheet);
}

function makeSheet({ lines, executable, assigns }) {
  const canStop = new Set(executable);
  const breakpoints = new Set();
  const rows = lines.map((pieces, i) => {
    const n = i + 1;
    const canBreak = canStop.has(n);
    const gutter = el(canBreak ? "button" : "span", { className: "gutter", textContent: n });
    if (canBreak) {
      gutter.type = "button";
      gutter.tabIndex = -1;
      gutter.title = t("Toggle breakpoint");
      gutter.ariaLabel = t(`Breakpoint on line ${n}`);
      gutter.setAttribute("aria-pressed", "false");
      gutter.onclick = () => {
        if (!breakpoints.delete(n)) breakpoints.add(n);
        gutter.setAttribute("aria-pressed", breakpoints.has(n));
      };
    }
    const pre = el("pre", {}, ...pieces.map(([cls, text]) =>
      cls ? el("span", { className: cls, textContent: text }) : text));
    pre.style.setProperty("--indent", pre.textContent.search(/\S|$/));
    return el("div", { className: "row" }, gutter, pre);
  });
  return { rows, assigns, breakpoints, trace: null };
}

/* After an input change, stay at the same place in the code: the same visit
   of the same line, or its last visit if there are now fewer. */
function samePlace(old, step, trace) {
  if (!old) return 0;
  if (step === old.lines.length - 1) return trace.lines.length - 1;  // stay at the end
  const matches = (t, i) => t.lines[i] === old.lines[step] && t.returns[i] === old.returns[step];
  let visits = 0;
  for (let i = 0; i <= step; i++) if (matches(old, i)) visits++;
  let found = 0;
  for (let i = 0; i < trace.lines.length && visits > 0; i++) {
    if (matches(trace, i)) { found = i; visits--; }
  }
  return found;
}

async function refreshTracker() {
  const visit = state.visit;
  const left = () => !state.tracking || visit !== state.visit;
  if (!track.sheets) await loadSource();
  if (left()) return;
  const image = state.images.image;
  const query = inputQuery();
  if (track.key !== query) {
    const { pseudo, ...code } = await getJson(`api/${state.alg.id}/trace?${query}`);
    if (left()) return;
    track.sheets.pseudo.trace = pseudo;
    track.sheets.code.trace = code;
    const { trace } = track.sheets[track.sheet];
    track.step = samePlace(track.trace, track.step, trace);
    track.trace = trace;
    track.key = query;
  }
  const { sheet } = track;
  const step = track.trace.steps?.[track.step] ?? track.step;
  const place = sheet === "pseudo" ? `${query}&pseudo=${pseudoLanguage()}` : query;
  showPosition();
  const now = await getJson(`api/${state.alg.id}/state?${place}&step=${step}`);
  if (left() || sheet !== track.sheet) return;
  $("output-image").src = now.image;
  $("output-note").textContent = ta(now.caption);
  showTile(now.tile, image);
  showPanels(now.panels);
  track.shown = { query: place, step };
  showVariables(now);
}

function showPosition() {
  const { lines, returns } = track.trace;
  const last = lines.length - 1;
  $("timeline").max = last;
  $("timeline").value = track.step;
  $("step-count").textContent = returns[track.step]
    ? t(`Line ${lines[track.step]} (returning), step ${track.step + 1} of ${last + 1}`)
    : t(`Line ${lines[track.step]}, step ${track.step + 1} of ${last + 1}`);
  for (const b of document.querySelectorAll("[data-go]")) {
    b.disabled = ["start", "back"].includes(b.dataset.go) ? track.step === 0 : track.step === last;
  }
  const line = lines[track.step];
  $("now-line").firstElementChild.textContent = `${line}  ${track.rows[line - 1].querySelector("pre").textContent.trim()}`;
  $("now-line").lastElementChild.textContent = `${track.step + 1} / ${last + 1}`;
  $("code").querySelector(".now")?.classList.remove("now");
  const row = track.rows[lines[track.step] - 1];
  row.classList.add("now");
  const box = $("code");
  const margin = row.offsetHeight * 3;
  if (row.offsetTop < box.scrollTop + margin ||
      row.offsetTop + margin > box.scrollTop + box.clientHeight) {
    box.scrollTop = row.offsetTop - box.clientHeight / 3;
  }
}

function plot(values) {
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  const scale = 28 / (high - low || 1);
  const w = 128 / values.length;
  const d = values.map((v, i) => `M${i * w} ${high * scale}v${-v * scale}h${w}v${v * scale}z`).join("");
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 128 28");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", d);
  svg.append(path);
  return svg;
}

/* ---------- extra panels ---------- */

function outline(svg, size, tile) {
  const ns = "http://www.w3.org/2000/svg";
  svg.setAttribute("viewBox", `0 0 ${size[0]} ${size[1]}`);
  const rect = document.createElementNS(ns, "rect");
  ["x", "y", "width", "height"].forEach((k, n) => rect.setAttribute(k, tile[n]));
  svg.append(rect);
  return svg;
}

/* The picture, enlarged without smoothing when its pixels get big. */
function pictureParts(p, box) {
  const img = el("img", { alt: p.title ? ta(p.title) : "" });
  img.onload = () => {
    const scale = Math.min(box.clientWidth / img.naturalWidth, box.clientHeight / img.naturalHeight);
    img.classList.toggle("pixels", scale >= 3);
  };
  img.src = p.thumb;
  return p.tile ? [img, outline(document.createElementNS("http://www.w3.org/2000/svg", "svg"), p.size, p.tile)] : [img];
}

function showPanels(panels) {
  $("panels").hidden = !panels.length;
  $("workspace").classList.toggle("no-views", !panels.length);
  $("panels").replaceChildren(...panels.map((p) => {
    const box = el("div");
    if (p.plot) {
      const svg = plot(p.plot);
      svg.setAttribute("preserveAspectRatio", "none");
      for (const m of p.markers) {
        const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
        const x = (m + 0.5) / p.plot.length * 128;
        Object.entries({ x1: x, x2: x, y1: 0, y2: 28 }).forEach(([k, v]) => line.setAttribute(k, v));
        svg.append(line);
      }
      box.append(svg);
    } else {
      box.append(...pictureParts(p, box));
    }
    const button = el("button", { type: "button", className: "extra", title: t("Enlarge") },
      el("span", { textContent: ta(p.title) }), box);
    button.onclick = () => openPanel(p);
    return button;
  }));
  if (popup.panel) {  // still open while stepping: show the new content
    const same = panels.find((p) => p.title === popup.panel);
    if (same) openPanel(same);
    else closePopup();
  }
}

function openPanel(p) {
  closePopup();
  popup.panel = p.title;
  $("popup-name").textContent = ta(p.title);
  $("popup-note").textContent = p.size ? p.size.join(" × ") : "";
  $("popup").hidden = false;
  $("popup-body").replaceChildren(...(p.plot ? [chart(p.plot, p.markers)] : pictureParts(p, $("popup-body"))));
}

/* ---------- enlarged preview ---------- */

const popup = { name: null, panel: null, request: 0 };  // showing a variable or a panel

function closePopup() {
  if (!popup.name && !popup.panel) return;
  popup.name = popup.panel = null;
  popup.request++;  // drops a reply that is still on its way
  $("popup").hidden = true;
}

/* Fetches the variable in full: the table only holds a reduced preview. */
async function openPopup(name) {
  const mine = ++popup.request;
  popup.name = name;
  popup.panel = null;
  const query = new URLSearchParams({ step: track.shown.step, name });
  try {
    const v = await getJson(`api/${state.alg.id}/variable?${track.shown.query}&${query}`);
    if (mine !== popup.request) return;
    $("popup-name").textContent = shownName(v);
    $("popup-note").textContent = `${shownText(v)}, ${v.type}` +
      (v.stretched ? `. ${t("Contrast stretched to make it visible")}` : "");
    $("popup").hidden = false;
    if (v.plot) {
      $("popup-body").replaceChildren(chart(v.plot));
    } else {
      $("popup-body").replaceChildren(...pictureParts({ ...v, title: t(`${v.name} as an image`) }, $("popup-body")));
    }
  } catch (err) {
    if (mine !== popup.request) return;
    closePopup();
    $("error").textContent = err.message;
  }
}

function chart(values, markers = []) {
  const n = values.length;
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  const span = high - low || 1;
  const format = (v) => String(Number(v.toPrecision(4)));

  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${n} 1`);
  svg.setAttribute("preserveAspectRatio", "none");
  const path = document.createElementNS(ns, "path");
  const zero = high / span;
  path.setAttribute("d", `M0 ${zero}` +
    values.map((v, i) => `V${(high - v) / span}H${i + 1}`).join("") + `V${zero}z`);
  svg.append(path);

  const cursor = el("div", { className: "cursor", hidden: true });
  const tip = el("div", { className: "tip", hidden: true });
  const area = el("div", { className: "plot" }, svg, cursor, tip);
  for (const m of markers) {
    const line = el("div", { className: "marker" });
    line.style.left = `${(m + 0.5) / n * 100}%`;
    area.append(line);
  }
  area.onpointermove = (e) => {
    const box = area.getBoundingClientRect();
    const i = Math.min(n - 1, Math.max(0, Math.floor((e.clientX - box.left) / box.width * n)));
    const at = (i + 0.5) / n;
    cursor.hidden = tip.hidden = false;
    cursor.style.left = `${at * 100}%`;
    tip.textContent = `[${i}] = ${format(values[i])}`;
    tip.style.left = at < 0.5 ? `calc(${at * 100}% + 10px)` : "";
    tip.style.right = at < 0.5 ? "" : `calc(${(1 - at) * 100}% + 10px)`;
  };
  area.onpointerleave = () => { cursor.hidden = tip.hidden = true; };

  const label = (text) => el("span", { textContent: text });
  return el("div", { className: "chart" },
    el("div", { className: "y" }, ...[high, (high + low) / 2, low].map((v) => label(format(v)))),
    area,
    el("div", { className: "x" }, label("0"), label(t("index")), label(n - 1)));
}

function setupPopup() {
  $("popup-close").onclick = closePopup;
  document.addEventListener("pointerdown", (e) => {
    // On a phone the step buttons take the place of the keys, which keep it open too.
    if (!e.target.closest("#popup, #step-bar")) closePopup();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closePopup(); });
}

/* Values of plain variables are Python, which stays as it is. Arrays are described in words. */
const shownText = (v) => (v.type.includes("[") ? ta(v.text) : v.text);
const shownName = (v) => (v.name === "return value" ? t("return value") : v.name);

function showVariables(now) {
  const returning = now.variables.some((v) => v.returned);
  $("stack").replaceChildren(...now.stack.flatMap((name, i) =>
    i === now.stack.length - 1 ? [el("b", { textContent: name })] : [`${name} › `]));

  const scope = now.stack.join("/");
  const before = track.previous?.scope === scope ? track.previous.values : null;
  const print = (v) => JSON.stringify([v.type, v.text, v.plot, v.thumb]);
  track.previous = { scope, values: new Map(now.variables.map((v) => [v.name, print(v)])) };

  const onLine = new Set(Array.from(track.rows[now.line - 1].querySelectorAll(".name"), (n) => n.textContent));
  const isChanged = (v) => before !== null && before.get(v.name) !== print(v);
  // On a return the line has already run, so nothing is about to change.
  const targets = returning ? [] : [...new Set(track.assigns[now.line] || [])];
  const next = targets.map((name) => now.variables.find((v) => v.name === name) ||
    { name, text: t("not set yet"), type: "", unset: true });
  const others = now.variables.filter((v) => !targets.includes(v.name));
  const used = others.filter((v) => v.returned || onLine.has(v.name));
  const rest = others.filter((v) => !used.includes(v));
  rest.sort((a, b) => isChanged(b) - isChanged(a));  // what the last step changed comes first

  const row = (v) => {
    const pic = el("td", { className: "pic" });
    if (v.plot || v.thumb) {
      const open = el("button", { type: "button", title: t("Enlarge"), ariaLabel: t(`Enlarge ${shownName(v)}`) },
        v.plot ? plot(v.plot) : el("img", { src: v.thumb, alt: "" }));
      open.onclick = () => openPopup(v.name);
      pic.append(open);
    }
    return el("tr", { className: v.unset ? "unset" : isChanged(v) ? "changed" : "" },
      el("th", { scope: "row", textContent: shownName(v) }),
      el("td", { className: "value", textContent: shownText(v) }), pic,
      el("td", { className: "type", textContent: v.type }));
  };
  const group = (title, vars) => vars.length
    ? [el("tr", { className: "group" }, el("td", { colSpan: 4, textContent: title })), ...vars.map(row)] : [];
  $("var-rows").replaceChildren(...group(t("Will change on this line"), next),
    ...group(returning ? t("Returned and used on this line") : t("Used on this line"), used),
    ...group(t("Other variables"), rest));
  $("vars").scrollTop = 0;

  // Stepping with the keyboard keeps the popup open on the same variable.
  if (popup.name) {
    if (now.variables.some((v) => v.name === popup.name && (v.plot || v.thumb))) openPopup(popup.name);
    else closePopup();
  }
}

function go(action) {
  if (inLab()) return goToStage(action);
  if (!track.trace) return;
  const { lines, depths, returns } = track.trace;
  const last = lines.length - 1;
  const from = track.step;
  const next = (test) => {
    for (let i = from + 1; i <= last; i++) if (test(i)) return i;
    return last;
  };
  track.step = {
    start: () => 0,
    back: () => Math.max(0, from - 1),
    into: () => Math.min(last, from + 1),
    over: () => next((i) => depths[i] <= depths[from]),
    out: () => next((i) => depths[i] < depths[from]),
    run: () => next((i) => !returns[i] && track.breakpoints.has(lines[i])),
  }[action]();
  refresh();
}

/* ---------- pages ---------- */

const pages = { groups: [], formats: [], version: "", homeScroll: 0, outdated: false };

function leaveAlgorithm() {
  if (state.alg) setTracking(false);
  closeSavedDialogs();
  closeImageDialogs();
  leaveLab();
  state.visit++;
  state.alg = null;
  state.images = {};
  state.params = {};
  for (const [name, ui] of Object.entries(inputUi)) {
    ui.panel.remove();
    ui.picker.remove();
    delete inputUi[name];
  }
  Object.assign(track, { key: "", trace: null, sheets: null, step: 0, rows: [], shown: null, previous: null });
  $("code").replaceChildren();
  $("output-image").removeAttribute("src");
  $("save-image").disabled = true;
  $("output-hist").replaceChildren();
  $("output-note").textContent = $("error").textContent = "";
  // The next tracker must not begin with what this one showed.
  for (const id of ["stack", "var-rows", "panels"]) $(id).replaceChildren();
  for (const node of [$("step-count"), ...$("now-line").children]) node.textContent = "";
  $("timeline").max = $("timeline").value = 0;
}

function openAlgorithm(alg) {
  startPython();
  $("page-title").textContent = ta(alg.title);
  $("lesson-open").href = `#${alg.slug}/lesson`;
  $("summary").textContent = ta(alg.summary);
  $("sheets").lastElementChild.textContent = alg.file.split("/").pop();
  state.alg = alg;
  $("workspace").classList.toggle("lab", inLab());
  $("params-title").textContent = inLab() ? t("Steps") : t("Parameters");
  for (const input of alg.inputs) state.images[input.name] = input.demos[0];
  buildInputs();
  buildControls();
  showPane(inLab() ? "stages" : "code");
  arrange();
  for (const input of alg.inputs) setImage(input.name, input.demos[0]);
}

/* The address decides what is shown: nothing for the home page, #canny for an
   algorithm, #canny/tracker for its tracker, #canny/lesson/intro for a lesson, #settings for the settings over
   the home page. So a phone's back gesture works. */
/* On the home page Python starts silently. */
function showLoading() {
  $("loading").hidden = !state.alg || Boolean(lesson.shown) || !$("loading").textContent;
}

function route() {
  const [slug, view, level] = location.hash.slice(1).split("/");
  const alg = pages.groups.flatMap((g) => g.algorithms).find((a) => a.slug === slug) || null;
  const reading = Boolean(alg) && view === "lesson";
  if (!reading) closeLesson();
  if (alg !== state.alg) {
    if (!$("home").hidden) pages.homeScroll = $("home").scrollTop;
    leaveAlgorithm();
  }
  const returning = $("home").hidden;
  $("home").hidden = Boolean(alg);
  $("page-header").hidden = $("workspace").hidden = !alg || reading;
  document.title = `${alg ? `${ta(alg.title)} - ` : ""}Image Processes`;
  if (!alg) {
    showLoading();
    if (pages.outdated) location.reload();
    if (returning) {
      $("home").scrollTop = pages.homeScroll;
      $("home").focus({ preventScroll: true });  // so that the arrow keys scroll it
    }
    updateHome();
    showSettings(slug === "settings");
    return;
  }
  showSettings(false);
  // A lesson does not need the page of its algorithm, which starts Python: a large download on phones.
  if (!state.alg && !reading) openAlgorithm(alg);
  if (reading) {
    closeImageDialogs();
    openLesson(alg, level);
  } else applyZoom();  // it needs the size of the picture
  showLoading();
  if (state.tracking !== (view === "tracker")) {
    setTracking(view === "tracker");
    refresh();
  }
}

function setup() {
  setupZoom();
  setupPopup();
  setupSaved();
  setupSaveImage();
  setupLesson();
  setupHome();
  setupUserImages();
  setupBackup();
  setupAbout();
  setupSettings();
  $("tracker-toggle").onclick = () => {
    location.hash = state.tracking ? state.alg.slug : `${state.alg.slug}/tracker`;
  };
  for (const tab of $("sheets").children) tab.onclick = () => { openSheet(tab.dataset.sheet); refresh(); };
  for (const tab of $("pane-tabs").children) tab.onclick = () => showPane(tab.dataset.pane);
  phone.onchange = () => { if (state.alg) arrange(); };
  addEventListener("resize", () => { if (state.alg) applyZoom(); });
  $("output-image").onload = showOutputHistogram;
  $("error").onclick = () => { if (phone.matches) $("error").textContent = ""; };
  $("file").onchange = () => {
    const [file] = $("file").files;
    if (file) addImage(state.uploadTo, () => file);
    $("file").value = "";  // lets the same file be picked again
  };
  $("reset").onclick = () => { buildControls(); refresh(); };
  $("timeline").oninput = () => {
    if (inLab()) chain.at = $("timeline").valueAsNumber;
    else if (!track.trace) return;
    else track.step = $("timeline").valueAsNumber;
    refresh();
  };
  document.querySelectorAll("[data-go]").forEach((b) => { b.onclick = () => go(b.dataset.go); });
  document.addEventListener("keydown", (e) => {
    const action = { F8: "run", F10: "over", F11: "into", "Shift+F10": "back", "Shift+F11": "out" }[
      (e.shiftKey ? "Shift+" : "") + e.key];
    if (!state.tracking || !action || document.querySelector("dialog[open]")) return;
    e.preventDefault();
    go(action);
  });
  python.onProgress = (text) => {
    $("loading").textContent = text && `${t(text)}...`;
    showLoading();
  };
  // A new version has arrived (sw.js). Not while an algorithm is open, as its inputs would be lost, nor a lesson.
  if (navigator.serviceWorker?.controller) {
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      pages.outdated = true;
      if (!state.alg && !lesson.shown && !backups.busy) location.reload();
    });
  }
}

async function start() {
  setup();
  Object.assign(pages, await getJson("api/config"));
  buildHome(pages.groups);
  addEventListener("hashchange", route);
  route();
  startPythonEarly();
}

start().catch((err) => { $("fatal").textContent = err.message; });
