"use strict";

/* Saving the output as a file. The suggested name holds the input, the
   algorithm and its parameters, such as demo_5_canny_gss_1_4_lt_8_ht_40.jpg.
   Its ending decides the format, at first that of the input. */
const saving = { query: "", ending: "" };

const ENDING = /\.([a-z][a-z0-9]*)$/i;  // not the .4 of a typed 1.4
const endingOf = (name) => ENDING.exec(name)?.[1].toLowerCase();
const knownEnding = (name) => pages.formats.includes(endingOf(name));
const withoutEnding = (name) => name.replace(ENDING, "");
/* Without the characters that some systems do not allow in file names. */
const cleanName = (name) => name.trim().replace(/[\\/:*?"<>|\s\u0000-\u001f]+/g, "_").replace(/^\.+/, "");

const paramsInName = (alg, params) => alg.params.flatMap((p) => [p.short, String(params[p.name]).replace(".", "_")]);

function suggestedName() {
  const { alg, images, params } = state;
  const [input, ...others] = alg.inputs.map(({ name }) => cleanName(withoutEnding(images[name].file)).slice(0, 60) || "image");
  const parts = inLab() ? [input, stepsInName() || alg.short] : [input, alg.short, ...others, ...paramsInName(alg, params)];
  return `${parts.join("_")}.${saving.ending}`;
}

function openSaveImage() {
  const { file } = state.images.image;
  saving.query = inputQuery();
  saving.ending = knownEnding(file) ? endingOf(file) : "png";
  $("image-name").value = suggestedName();
  $("image-formats").textContent = t(`Change the ending to save in another format: ${pages.formats.join(", ")}`);
  checkImageName();
  $("image-dialog").showModal();
}

/* Only an ending, such as .png */
const onlyEnding = (name) => /^\.+[a-z][a-z0-9]*$/i.test(name.trim()) && knownEnding(name.trim());

/* The file name to save under, or null if the typed one is not possible. */
function typedImageName() {
  const name = cleanName($("image-name").value);
  if (!withoutEnding(name) || onlyEnding($("image-name").value)) return null;
  if (!endingOf(name)) return `${name.replace(/\.+$/, "")}.${saving.ending}`;
  return knownEnding(name) ? name : null;
}

function checkImageName() {
  const name = cleanName($("image-name").value);
  const unknown = endingOf(name) && !knownEnding(name);
  $("image-confirm").disabled = !typedImageName();
  $("image-message").textContent = unknown ? t(`.${endingOf(name)} is not a possible format.`)
    : onlyEnding($("image-name").value) ? t("Type a name before the ending.") : "";
}

async function saveImage(event) {
  event.preventDefault();
  const name = typedImageName();
  if (!name) return;
  const { visit } = state;
  $("image-confirm").disabled = true;
  try {
    const res = await request(`api/${state.alg.id}/run?${saving.query}&format=${endingOf(name)}`);
    const url = URL.createObjectURL(await res.blob());
    if (visit === state.visit && $("image-dialog").open) {  // not cancelled meanwhile
      el("a", { href: url, download: name }).click();
      $("image-dialog").close();
    }
    setTimeout(() => URL.revokeObjectURL(url), 60000);  // the browser may still be reading it
  } catch (err) {
    $("image-message").textContent = err.message;
  } finally {
    $("image-confirm").disabled = false;
  }
}

function setupSaveImage() {
  const dialog = $("image-dialog");
  $("save-image").onclick = openSaveImage;
  $("image-form").onsubmit = saveImage;
  $("image-name").oninput = checkImageName;
  $("image-cancel").onclick = () => dialog.close();
  dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };  // beside it
}
