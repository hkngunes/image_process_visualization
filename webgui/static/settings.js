"use strict";

/* The settings page. It comes down over the home page: by pulling down at the
   top, or with the button there. Its address is #settings, so a phone's back
   gesture closes it. Changes apply at once. */
const settings = { open: false, pushed: false };  // pushed: closing can go back in the history

function showSettings(open) {
  const page = $("settings");
  page.classList.toggle("open", open);
  page.inert = !open;
  $("home").inert = open;
  if (open === settings.open) return;
  settings.open = open;
  if (open) $("settings-close").focus({ preventScroll: true });
  else {
    settings.pushed = false;
    $("home").focus({ preventScroll: true });
  }
}

function openSettings() {
  if (settings.open) return;
  showSettings(true);
  settings.pushed = true;
  location.hash = "settings";
}

function closeSettings() {
  if (!settings.open) return;
  const { pushed } = settings;
  showSettings(false);
  if (pushed) history.back();
  else history.replaceState(null, "", location.pathname + location.search);
}

/* Lets a finger or the mouse move the page. way: 1 pulls it down, -1 pushes it up. */
function pullable(area, way, canStart, done) {
  const page = $("settings");
  let grip = null;
  const begin = (x, y, target) => {
    grip = canStart(target) ? { x, y, time: performance.now(), pulled: null } : null;
  };
  /* True while the page follows, so that nothing else should. */
  const drag = (x, y) => {
    if (!grip) return false;
    const distance = (y - grip.y) * way;
    if (grip.pulled === null) {
      if (Math.hypot(x - grip.x, y - grip.y) < 4) return false;
      if (distance <= Math.abs(x - grip.x)) {  // another direction: leave it to the browser
        grip = null;
        return false;
      }
      document.body.classList.add("pulling");
    }
    grip.pulled = Math.min(page.offsetHeight, Math.max(0, distance));
    page.style.transform = `translateY(${way * grip.pulled - (way === 1 ? page.offsetHeight : 0)}px)`;
    return true;
  };
  const end = (cancelled) => {
    const { pulled, time } = grip || {};
    grip = null;
    if (pulled == null) return;
    const quick = pulled > 40 && pulled / (performance.now() - time) > .4;
    if (!cancelled && (quick || pulled > Math.min(140, page.offsetHeight / 4))) done();
    document.body.classList.remove("pulling");
    page.style.transform = "";  // glides to its place from here
  };

  area.addEventListener("touchstart", (e) => {
    if (e.touches.length > 1) end(true);
    else begin(e.touches[0].clientX, e.touches[0].clientY, e.target);
  }, { passive: true });
  area.addEventListener("touchmove", (e) => {
    if (drag(e.touches[0].clientX, e.touches[0].clientY) && e.cancelable) e.preventDefault();
  }, { passive: false });
  area.addEventListener("touchend", () => end(false));
  area.addEventListener("touchcancel", () => end(true));

  area.addEventListener("pointerdown", (e) => {
    if (e.pointerType !== "mouse" || e.button !== 0 || e.target.closest("a, label")) return;
    begin(e.clientX, e.clientY, e.target);
    const moved = (m) => { drag(m.clientX, m.clientY); };
    const stop = (m) => {
      removeEventListener("pointermove", moved);
      removeEventListener("pointerup", stop);
      removeEventListener("pointercancel", stop);
      end(m.type === "pointercancel");
    };
    addEventListener("pointermove", moved);
    addEventListener("pointerup", stop);
    addEventListener("pointercancel", stop);
  });
}

function buildChoices(box, choices, current, choose) {
  box.replaceChildren(...Object.entries(choices).map(([code, name]) => {
    const choice = el("input", { type: "radio", name: box.id, value: code, checked: code === current });
    choice.onchange = () => choose(code);
    return el("label", { ...(choices === LANGUAGES && { lang: code }) }, choice, el("span", { textContent: name }));
  }));
}

function buildThemeChoices() {
  buildChoices($("themes"), { light: t("Light"), dark: t("Dark"), system: t("System") }, chosenTheme, setTheme);
}

function setupSettings() {
  buildThemeChoices();
  followScreens();
  addEventListener("storage", (e) => {  // changed in another tab
    if (e.key !== THEME_KEY) return;
    chosenTheme = savedTheme();
    applyTheme();
    buildThemeChoices();
  });
  buildChoices($("languages"), LANGUAGES, language, (code) => {
    setLanguage(code);
    buildHome(pages.groups);
    updateHome();
    buildThemeChoices();
  });
  buildChoices($("pseudo-languages"), LANGUAGES, pseudoLanguage(), setPseudoLanguage);
  $("settings-open").onclick = openSettings;
  $("settings-close").onclick = closeSettings;
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSettings(); });

  pullable($("home"), 1, () => $("home").scrollTop <= 0, openSettings);
  const page = $("settings");
  pullable(page, -1, () => page.scrollTop + page.clientHeight >= page.scrollHeight - 1, closeSettings);
}
