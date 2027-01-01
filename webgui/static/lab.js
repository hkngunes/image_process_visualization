"use strict";

/* The lab: algorithms applied one after another (webgui/lab.py). Its page is that
   of an algorithm, with a list of steps in place of the parameters. Its tracker
   shows the main stages of every step instead of lines of code. */
const chain = {
  steps: [],     // {key, alg, params, inputs: {name of the input: name in inputUi}}
  open: null,    // key of the step whose settings are shown
  made: 0,       // counts steps, for their keys
  query: "",     // what the stages on screen belong to
  groups: [],    // the stages per step: [{title, stages: [{title, text, thumb}]}], first the input
  at: 0,         // number of the shown stage, counted over all steps
};

const SETTINGS_ICON = "M3 6h8M15 6h2M3 14h2M9 14h8M11 6a2 2 0 1 0 4 0a2 2 0 1 0-4 0M5 14a2 2 0 1 0 4 0a2 2 0 1 0-4 0";
const UP_ICON = "M10 16V4M5 9l5-5 5 5";
const REMOVE_ICON = "M5 5l10 10M15 5L5 15";

const inLab = () => Boolean(state.alg?.steps);
const labGroups = () => pages.groups.filter((g) => g.algorithms.some((a) => !a.steps));
const findAlgorithm = (id) => labGroups().flatMap((g) => g.algorithms).find((a) => a.id === id);

const labQuery = () => new URLSearchParams({
  image: state.images.image.id,
  steps: JSON.stringify(chain.steps.map(({ alg, params, inputs }) => ({
    id: alg.id, params,
    images: Object.fromEntries(Object.entries(inputs).map(([name, place]) => [name, state.images[place].id])),
  }))),
}).toString();

/* ---------- the steps ---------- */

/* steps: [{id, params, images, keys}], where images has demo images and keys
   the user's own, by input. Both may be missing. */
function buildChain(steps = state.alg.steps) {
  for (const step of chain.steps) dropStep(step);
  chain.steps = steps.map(makeStep);
  chain.open = null;
  showChain();
}

function makeStep({ id, params = {}, images = {}, keys = {} }) {
  const step = { key: ++chain.made, alg: findAlgorithm(id), inputs: {} };
  step.params = usableParams(params, step.alg.params);
  for (const input of step.alg.inputs.slice(1)) {
    const place = `${input.name}-${step.key}`;
    step.inputs[input.name] = place;
    const ui = inputUi[place] = makeInput({ ...input, name: place });
    ui.inStep = true;
    ui.picker.append(ui.tools);
    ui.upload.textContent = t("Upload");
    setImage(place, input.demos.find((demo) => demo.id === images[input.name]) || input.demos[0]);
    if (keys[input.name]) openUserImage(place, keys[input.name]);
  }
  if (step.alg.inputs.length > 1) showUserImages();
  return step;
}

function dropStep(step) {
  for (const place of Object.values(step.inputs)) {
    inputUi[place]?.picker.remove();
    delete inputUi[place];
    delete state.images[place];
  }
}

/* focus: selector of what to focus afterwards, as the old elements are gone */
function changeChain(focus) {
  showChain();
  $("controls").querySelector(focus)?.focus();
  refresh();
}

function algorithmSelect(label, chosen) {
  const select = el("select", { ariaLabel: label }, ...labGroups().map((group) => {
    const options = el("optgroup", { label: ta(group.title) });
    options.append(...group.algorithms.map((a) => el("option", { value: a.id, textContent: ta(a.title) })));
    return options;
  }));
  if (chosen) select.value = chosen;
  return select;
}

function stepButton(shape, label, onclick, disabled = false) {
  const button = el("button", { type: "button", title: label, ariaLabel: label, disabled, onclick }, icon(shape));
  return button;
}

function showChain() {
  const rows = chain.steps.map((step, i) => {
    const title = ta(step.alg.title);
    const select = algorithmSelect(t(`Algorithm of step ${i + 1}`), step.alg.id);
    select.onchange = () => {
      dropStep(step);
      const other = chain.steps[i] = makeStep({ id: select.value });
      if (chain.open === step.key) chain.open = other.key;
      changeChain(`[data-key="${other.key}"] select`);
    };
    const about = el("p", { className: "about", textContent: describeParams(step.params, step.alg.params) });
    const open = chain.open === step.key;
    const settings = stepButton(SETTINGS_ICON, t(`Settings of ${title}`), () => {
      chain.open = open ? null : step.key;
      showChain();
      $("controls").querySelector(`[data-key="${step.key}"] .settings`).focus();
      if (!open) $("controls").querySelector(".step-settings").scrollIntoView({ block: "nearest" });
      for (const place of Object.values(step.inputs)) scrollToChosen(inputUi[place].images);
    });
    settings.classList.add("settings");
    settings.setAttribute("aria-expanded", open);
    const up = stepButton(UP_ICON, t(`Move ${title} up`), () => {
      chain.steps.splice(i - 1, 2, step, chain.steps[i - 1]);
      changeChain(`[data-key="${step.key}"] ${i > 1 ? ".up" : ".settings"}`);
    }, i === 0);
    up.classList.add("up");
    const remove = stepButton(REMOVE_ICON, t(`Remove ${title}`), () => {
      dropStep(step);
      chain.steps.splice(i, 1);
      changeChain(".add select");
    });
    const row = el("li", { className: "step" },
      el("span", { className: "count", textContent: i + 1 }), select, settings, up, remove, about);
    row.dataset.key = step.key;
    if (open) {
      row.append(el("div", { className: "step-settings" },
        ...Object.values(step.inputs).map((place) => inputUi[place].picker),
        ...step.alg.params.map((p) => makeControl(p, step.params[p.name], (value) => {
          step.params[p.name] = value;
          about.textContent = describeParams(step.params, step.alg.params);
          refresh();
        }))));
    }
    return row;
  });

  const add = algorithmSelect(t("Add an algorithm"));
  add.prepend(el("option", { value: "", textContent: t("Add an algorithm...") }));
  add.value = "";
  add.onchange = () => {
    const step = makeStep({ id: add.value });
    chain.steps.push(step);
    // After the last possible step a note takes the place of this list.
    changeChain(chain.steps.length < state.alg.max_steps ? ".add select" : `[data-key="${step.key}"] select`);
    $("controls").querySelector(".chain > :last-child").scrollIntoView({ block: "nearest" });
  };
  const full = chain.steps.length >= state.alg.max_steps;
  const last = full ? el("li", { className: "step full", textContent: t(`Up to ${state.alg.max_steps} steps are possible.`) })
    : el("li", { className: "step add" }, el("span", { className: "count", textContent: "+" }), add);
  $("controls").replaceChildren(el("ol", { className: "chain" }, ...rows, last));
}

/* ---------- saving ---------- */

/* As text, because saved parameters hold only simple values (backup.js). */
const chainToSave = () => JSON.stringify(chain.steps.map(({ alg, params, inputs }) => {
  const images = {}, keys = {};
  for (const [name, place] of Object.entries(inputs)) {
    const { id, key, sent } = state.images[place];
    if (!sent) images[name] = id;
    else if (key) keys[name] = key;
  }
  return { id: alg.id, params, images, keys };
}));

/* The saved steps as far as this version knows them. They may come from a backup of anyone. */
function usableSteps(text) {
  const part = (value) => (value && typeof value === "object" ? value : {});
  const words = (value) => Object.fromEntries(Object.entries(part(value)).filter(([, v]) => typeof v === "string"));
  let steps = [];
  try { steps = JSON.parse(text); } catch { /* damaged */ }
  return (Array.isArray(steps) ? steps : []).map(part).filter((step) => findAlgorithm(step.id)).slice(0, state.alg.max_steps)
    .map((step) => ({
      id: step.id, params: usableParams(part(step.params), findAlgorithm(step.id).params),
      images: words(step.images), keys: words(step.keys),
    }));
}

const describeSteps = (steps) => steps.map((step, i) => `${i + 1}. ${ta(findAlgorithm(step.id).title)}`).join(", ") || t("No steps");

/* The steps in a suggested name. Without their parameters if it gets too long. */
function stepsInName(limit = 130) {
  const all = chain.steps.flatMap(({ alg, params }) => [alg.short, ...paramsInName(alg, params)]).join("_");
  return all.length <= limit ? all : chain.steps.map(({ alg }) => alg.short).join("_");
}

/* ---------- the tracker: stage by stage ---------- */

/* The step and the stage in it that a number over all steps stands for. */
function placeOf(number) {
  let step = 0;
  while (number >= chain.groups[step].stages.length) number -= chain.groups[step++].stages.length;
  return { step, stage: number };
}

const stageCount = () => chain.groups.reduce((sum, group) => sum + group.stages.length, 0);

async function refreshStages() {
  const visit = state.visit;
  const left = () => !state.tracking || visit !== state.visit;
  const query = labQuery();
  if (chain.query !== query) {
    const { steps } = await getJson(`api/lab/stages?${query}`);
    if (left()) return;
    const place = chain.groups.length ? placeOf(chain.at) : { step: 0, stage: 0 };
    chain.groups = steps;
    chain.query = query;
    // Stay at the same stage of the same step, as far as it still exists.
    const step = Math.min(place.step, steps.length - 1);
    chain.at = steps.slice(0, step).reduce((sum, group) => sum + group.stages.length, 0)
      + Math.min(place.stage, steps[step].stages.length - 1);
    buildStages();
  }
  showStagePosition();
  const now = await getJson(`api/lab/stage?${query}&number=${chain.at}`);
  if (left()) return;
  $("output-image").src = now.image;
  $("output-note").textContent = ta(now.caption);
  showTile(null, state.images.image);
  showPanels(now.panels);
}

function buildStages() {
  let number = 0;
  $("stage-list").replaceChildren(...chain.groups.map((group, i) => {
    const cards = group.stages.map((stage) => {
      const mine = number++;
      const button = el("button", { type: "button", className: "stage-card" }, el("img", { src: stage.thumb, alt: "" }),
        el("span", {}, el("strong", { textContent: ta(stage.title) }), el("span", { textContent: ta(stage.text) })));
      button.onclick = () => { chain.at = mine; refresh(); };
      return button;
    });
    return el("section", {}, ...(i ? [el("h3", { textContent: `${i}. ${ta(group.title)}` })] : []), ...cards);
  }));
}

function showStagePosition() {
  const count = stageCount();
  const { step, stage } = placeOf(chain.at);
  $("timeline").max = count - 1;
  $("timeline").value = chain.at;
  $("step-count").textContent = t(`Stage ${chain.at + 1} of ${count}`);
  const [name, position] = $("now-line").children;
  name.textContent = (step ? `${step}. ${ta(chain.groups[step].title)}: ` : "") + ta(chain.groups[step].stages[stage].title);
  position.textContent = `${chain.at + 1} / ${count}`;
  for (const button of document.querySelectorAll("[data-go]")) {
    button.disabled = ["start", "back"].includes(button.dataset.go) ? chain.at === 0 : chain.at === count - 1;
  }
  const list = $("stage-list");
  list.querySelectorAll(".stage-card").forEach((card, n) => {
    if (n !== chain.at) return card.removeAttribute("aria-current");
    card.setAttribute("aria-current", "step");
    const top = card.offsetTop, bottom = top + card.offsetHeight;
    if (top < list.scrollTop + 40 || bottom > list.scrollTop + list.clientHeight) {
      list.scrollTop = top - (list.clientHeight - card.offsetHeight) / 2;
    }
  });
}

function goToStage(action) {
  if (!chain.groups.length) return;
  const last = stageCount() - 1;
  chain.at = { start: 0, back: Math.max(0, chain.at - 1), out: Math.max(0, chain.at - 1), run: last }[action] ?? Math.min(last, chain.at + 1);
  refresh();
}

function leaveLab() {
  Object.assign(chain, { steps: [], open: null, query: "", groups: [], at: 0 });
  $("stage-list").replaceChildren();
}
