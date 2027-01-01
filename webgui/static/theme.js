"use strict";

/* The theme: light, dark or that of the system. Runs before the page is shown.
   style.css has the colours of both. */
const THEME_KEY = "image-algorithms/theme";
const THEMES = ["light", "dark", "system"];
const systemIsLight = matchMedia("(prefers-color-scheme: light)");
let chosenTheme = savedTheme();

function savedTheme() {
  let saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch { /* storage is blocked */ }
  return THEMES.includes(saved) ? saved : "system";
}

function setTheme(theme) {
  chosenTheme = theme;
  try { localStorage.setItem(THEME_KEY, theme); } catch { /* lasts until the page is closed */ }
  applyTheme();
}

function applyTheme() {
  const system = systemIsLight.matches ? "light" : "dark";
  document.documentElement.dataset.theme = chosenTheme === "system" ? system : chosenTheme;
  colourFrame();
}

/* The browser's or phone's own bar gets the colour of the screen below it. */
function colourFrame() {
  const light = document.documentElement.dataset.theme === "light";
  const shown = document.querySelector("#settings.open, #lesson:not([hidden])")
    || document.querySelector("#home:not([hidden])") || document.body;
  document.querySelector('meta[name="theme-color"]').content =
    shown ? getComputedStyle(shown).backgroundColor : light ? "#e4e4e4" : "#1b1b1b";  // --bg, not loaded yet
}

function followScreens() {
  const observer = new MutationObserver(colourFrame);
  for (const id of ["settings", "home", "lesson"]) {
    observer.observe(document.getElementById(id), { attributeFilter: ["class", "hidden", "data-level"] });
  }
}

applyTheme();
systemIsLight.addEventListener("change", applyTheme);
