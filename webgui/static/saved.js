"use strict";

/* Saved parameters. They stay in this browser (localStorage), in one list per
   algorithm: [{name, params}], newest first. */
const savedKey = () => `image-algorithms/saved/${state.alg.id}`;

function readSaved() {
  try {
    const list = JSON.parse(localStorage.getItem(savedKey()));
    return Array.isArray(list) ? list.filter((s) => s && typeof s.name === "string" && s.params) : [];
  } catch {
    return [];  // storage is blocked or damaged
  }
}

const writeSaved = (list) => localStorage.setItem(savedKey(), JSON.stringify(list));

/* The algorithm may have changed since saving: unknown parameters are dropped
   and those that are missing or no longer valid get their default. */
function usableParams(saved, params = state.alg.params) {
  return Object.fromEntries(params.map((p) => {
    const value = saved[p.name];
    const valid = p.options ? p.options.some(([option]) => option === value)
      : typeof value === "number" && value >= p.min && value <= p.max;
    return [p.name, valid ? value : p.default];
  }));
}

const describeParams = (values, params = state.alg.params) => params.map((p) => {
  const option = p.options?.find(([value]) => value === values[p.name]);
  return `${ta(p.label)}: ${option ? ta(option[1]) : values[p.name]}`;
}).join(", ");

/* The lab saves its steps. In the list they are {steps: text}. */
const toSave = () => (inLab() ? { steps: chainToSave() } : { ...state.params });
const usable = (saved) => (inLab() ? { steps: usableSteps(saved.steps) } : usableParams(saved));
const describeSaved = (values) => (inLab() ? describeSteps(values.steps) : describeParams(values));

/* The parameters as in the name of a saved image, such as gss_1_4_lt_8_ht_40. A number
   is added if other parameters have this name, as saving would replace them. */
function suggestedSaveName() {
  const { alg, params } = state;
  const all = (inLab() ? stepsInName(60) : paramsInName(alg, params).join("_")) || alg.short;
  const print = (values) => JSON.stringify(usable(values));
  const now = print(toSave());
  const others = new Set(readSaved().filter((s) => print(s.params) !== now).map((s) => s.name));
  let name = all.slice(0, 60);
  for (let n = 2; others.has(name); n++) name = `${all.slice(0, 56)}_${n}`;
  return name;
}

function openSave() {
  $("save-name").value = suggestedSaveName();
  checkSaveName();
  $("save-note").textContent = describeSaved(usable(toSave()));
  $("save-dialog").showModal();
  $("save-name").select();  // typing replaces it
}

function checkSaveName() {
  const name = $("save-name").value.trim();
  const taken = readSaved().some((s) => s.name === name);
  $("save-confirm").disabled = !name;
  $("save-confirm").textContent = taken ? t("Replace") : t("Save");
  $("save-message").textContent = taken ? t("This name is already used. Saving replaces it.") : "";
}

function save(event) {
  event.preventDefault();
  const name = $("save-name").value.trim();
  if (!name) return;
  try {
    writeSaved([{ name, params: toSave() }, ...readSaved().filter((s) => s.name !== name)]);
    $("save-dialog").close();
  } catch {
    $("save-message").textContent = t("This browser does not allow saving, or its storage is full.");
  }
}

function openLoad() {
  showSaved();
  $("load-dialog").showModal();
}

function showSaved() {
  const list = readSaved();
  $("load-title").textContent = t(`Saved for ${ta(state.alg.title)}`);
  $("load-empty").hidden = list.length > 0;
  $("load-list").replaceChildren(...list.map(({ name, params }) => {
    const values = usable(params);
    const load = el("button", { type: "button", className: "saved" },
      el("strong", { textContent: name }), el("span", { textContent: describeSaved(values) }));
    load.onclick = () => {
      $("load-dialog").close();
      buildControls(values);
      refresh();
    };
    const remove = el("button", { type: "button", textContent: t("Delete"), ariaLabel: t(`Delete ${name}`) });
    remove.onclick = () => {
      if (!remove.classList.contains("sure")) {  // the first press only asks
        remove.classList.add("sure");
        remove.textContent = t("Sure?");
        remove.ariaLabel = t(`Really delete ${name}?`);
        return;
      }
      writeSaved(readSaved().filter((s) => s.name !== name));
      showSaved();
      $("load-close").focus();
    };
    remove.onblur = () => {
      remove.classList.remove("sure");
      remove.textContent = t("Delete");
      remove.ariaLabel = t(`Delete ${name}`);
    };
    return el("li", {}, load, remove);
  }));
}

function closeSavedDialogs() {
  $("save-dialog").close();
  $("load-dialog").close();
  $("image-dialog").close();
}

function setupSaved() {
  $("save").onclick = openSave;
  $("load").onclick = openLoad;
  $("save-form").onsubmit = save;
  $("save-name").oninput = checkSaveName;
  $("save-cancel").onclick = $("load-close").onclick = closeSavedDialogs;
  for (const dialog of [$("save-dialog"), $("load-dialog")]) {
    dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };  // beside it
  }
}
