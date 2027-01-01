"use strict";

/* The home page: one screen per group, with objects floating behind it that
   webgui/backdrops.py made with the algorithms of that group. The lab shows some of every group.

   Scrolling drives all movement: see move(). It sets the styles of each part
   directly, because a CSS variable on the whole screen made every frame slow. */

/* x and y: centre in percent of the screen. size: in percent of its shorter
   side. depth: how far it moves while scrolling, negative for the far ones.
   Those with front are drawn over the cards. */
const BACKDROPS = {
  "Lab": {
    accent: "240 190 70",
    objects: [
      { file: "segmentation-heap", x: 48, y: 72, size: 140, depth: -28, opacity: .28 },
      { file: "filtering-ring", x: 88, y: 15, size: 54, depth: 40, opacity: .9 },
      { file: "histogram-cube", x: 4, y: 48, size: 44, depth: 80, opacity: .75 },
      { file: "frequency-gem", x: 97, y: 66, size: 38, depth: 110, opacity: .75 },
      { file: "edges-ball", x: 55, y: 7, size: 30, depth: 15, opacity: .65 },
      { file: "filtering-pill", x: 2, y: 97, size: 34, depth: 170, opacity: .5, front: true },
    ],
  },
  "Histogram and intensity": {
    accent: "255 116 84",
    objects: [
      { file: "histogram-bars", x: 50, y: 74, size: 150, depth: -25, opacity: .3 },
      { file: "histogram-ring", x: 88, y: 15, size: 56, depth: 35, opacity: .9 },
      { file: "histogram-ball", x: 4, y: 52, size: 34, depth: 70, opacity: .55 },
      { file: "histogram-cube", x: 96, y: 68, size: 36, depth: 110, opacity: .7 },
      { file: "histogram-pill", x: 52, y: 6, size: 30, depth: 15, opacity: .6 },
      { file: "histogram-cube", x: 2, y: 98, size: 30, depth: 170, opacity: .5, front: true },
    ],
  },
  "Filtering": {
    accent: "70 190 210",
    objects: [
      { file: "filtering-ball", x: 30, y: 62, size: 110, depth: -30, opacity: .35 },
      { file: "filtering-ring", x: 86, y: 14, size: 58, depth: 40, opacity: .95 },
      { file: "filtering-cube", x: 3, y: 46, size: 44, depth: 80, opacity: .75 },
      { file: "filtering-gem", x: 98, y: 62, size: 34, depth: 100, opacity: .7 },
      { file: "filtering-pill", x: 55, y: 7, size: 40, depth: 10, opacity: .7 },
      { file: "filtering-ball", x: 99, y: 97, size: 46, depth: 180, opacity: .55, front: true },
    ],
  },
  "Edges and shapes": {
    accent: "150 215 80",
    objects: [
      { file: "edges-gem", x: 42, y: 64, size: 140, depth: -30, opacity: .28 },
      { file: "edges-cube", x: 87, y: 15, size: 54, depth: 40, opacity: .95 },
      { file: "edges-ring", x: 3, y: 50, size: 60, depth: 75, opacity: .8 },
      { file: "edges-ball", x: 97, y: 66, size: 52, depth: 110, opacity: .7 },
      { file: "edges-gem", x: 56, y: 7, size: 24, depth: 15, opacity: .6 },
      { file: "edges-cube", x: 2, y: 98, size: 32, depth: 170, opacity: .5, front: true },
    ],
  },
  "Segmentation and morphology": {
    accent: "160 128 255",
    objects: [
      { file: "segmentation-heap", x: 46, y: 62, size: 135, depth: -28, opacity: .25 },
      { file: "segmentation-ring", x: 89, y: 13, size: 54, depth: 40, opacity: .9 },
      { file: "segmentation-blob", x: 3, y: 50, size: 56, depth: 80, opacity: .7 },
      { file: "segmentation-ball", x: 98, y: 68, size: 34, depth: 110, opacity: .7 },
      { file: "segmentation-heap", x: 60, y: 6, size: 34, depth: 12, opacity: .7 },
      { file: "segmentation-blob", x: 99, y: 98, size: 34, depth: 180, opacity: .55, front: true },
    ],
  },
  "Frequency": {
    accent: "80 130 255",
    objects: [
      { file: "frequency-water", x: 50, y: 78, size: 190, depth: -25, opacity: .7 },
      { file: "frequency-gem", x: 86, y: 20, size: 56, depth: 40, opacity: .9 },
      { file: "frequency-slow", x: 6, y: 45, size: 84, depth: 75, opacity: .8 },
      { file: "frequency-fast", x: 92, y: 66, size: 76, depth: 100, opacity: .8 },
      { file: "frequency-slow", x: 52, y: 8, size: 44, depth: 15, opacity: .55 },
    ],
  },
};

const home = { screens: [], frame: 0, current: -1 };
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/* Also called again when the language changes. */
function buildHome(groups) {
  home.current = -1;
  home.screens = groups.filter((g) => g.algorithms.length).map((group, i, all) => {
    const { accent = "150 150 150", objects = [] } = BACKDROPS[group.title] || {};
    const next = all[i + 1];
    const title = el("h2", { id: `group-${i}`, ariaLabel: ta(group.title) },
      ...ta(group.title).split(" ").flatMap((word) => [el("span", { textContent: word, ariaHidden: "true" }), " "]));
    const cards = el("div", { className: "cards" }, ...group.algorithms.map((alg) => card(alg)));
    cards.dataset.count = group.algorithms.length;
    const below = el("button", { type: "button", className: "next", textContent: next ? ta(next.title) : "" });
    below.onclick = () => showScreen(i + 1);
    below.hidden = !next;
    const screen = el("section", { className: "screen" }, title, cards, below);
    screen.setAttribute("aria-labelledby", title.id);
    const dot = el("button", { type: "button", ariaLabel: ta(group.title) }, el("span", { textContent: ta(group.title) }));
    dot.onclick = () => showScreen(i);
    const layer = (front) => {
      const box = el("div", { className: "backdrop" }, ...objects.filter((o) => Boolean(o.front) === front).map(floating));
      box.style.setProperty("--accent", accent);
      return box;
    };
    const layers = [layer(false), layer(true)];
    return {
      screen, dot, layers, title, cards, below, d: null,
      words: [...title.children], cardList: [...cards.children],
      previews: [...cards.querySelectorAll(".preview")],
      floating: [0, 1].flatMap((front) => objects.filter((o) => Boolean(o.front) === Boolean(front))
        .map((object, n) => ({ node: layers[front].children[n], depth: object.depth }))),
    };
  });
  $("groups").replaceChildren(...home.screens.map((s) => s.screen));
  $("rail").replaceChildren(...home.screens.map((s) => s.dot));
  $("behind").replaceChildren(...home.screens.map((s) => s.layers[0]));
  $("before").replaceChildren(...home.screens.map((s) => s.layers[1]));
}

function floating(object, i) {
  const box = el("span", { className: "floating" },
    el("span", {}, el("img", { src: `bg-${object.file}.webp`, alt: "", decoding: "async" })));
  for (const key of ["x", "y", "size", "depth", "opacity"]) box.style.setProperty(`--${key}`, object[key]);
  box.style.setProperty("--i", i);
  return box;
}

function card(alg) {
  const picture = el("div", { className: "preview" },
    el("img", { src: alg.before, alt: "" }), el("img", { src: alg.after, alt: "" }));
  const link = el("a", { className: "card", href: `#${alg.slug}` }, picture,
    el("h3", { textContent: ta(alg.title) }), el("p", { textContent: ta(alg.summary) }));
  // The border between before and after follows the mouse.
  link.onpointermove = (e) => {
    if (e.pointerType !== "mouse") return;
    const box = picture.getBoundingClientRect();
    picture.style.setProperty("--cut", Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)));
  };
  link.onpointerleave = () => picture.style.removeProperty("--cut");
  return link;
}

const showScreen = (i) =>
  home.screens[i].screen.scrollIntoView({ behavior: calm.matches ? "auto" : "smooth", block: "start" });

/* Shows a screen d screens away from its place: -1 above, 0 here, 1 below.
   Only transforms and opacity, which phones animate smoothly, and the border
   between before and after, which sweeps in. */
function move(s, d) {
  if (s.d === d) return;
  s.d = d;
  const away = Math.abs(d);
  for (const node of [s.screen, ...s.layers]) node.classList.toggle("away", away === 1);
  if (away === 1) return;
  s.title.style.opacity = s.cards.style.opacity = 1 - away;
  s.below.style.opacity = 1 - Math.min(1, away * 3);
  for (const layer of s.layers) layer.style.opacity = 1 - away;
  if (calm.matches) return;
  s.words.forEach((word, i) => { word.style.transform = `translate3d(${d * (i + 1) * 16}vw, 0, 0)`; });
  s.cardList.forEach((node, i) => {
    node.style.transform = `translate3d(0, ${d * (i * 9 + 6)}vh, 0) rotateX(${d * -28}deg) scale(${1 - away * .1})`;
  });
  for (const picture of s.previews) picture.style.setProperty("--sweep", away / 2);
  for (const { node, depth } of s.floating) {
    node.style.transform = `translate3d(-50%, -50%, 0) translate3d(0, ${d * depth}vh, 0) rotate(${d * depth * .35}deg) scale(${1 - d * .15})`;
  }
}

function updateHome() {
  home.frame = 0;
  const height = $("home").clientHeight;
  if (!height) return;  // an algorithm is open
  const places = home.screens.map(({ screen }) => screen.getBoundingClientRect());
  let current = 0;
  home.screens.forEach((s, i) => {
    // A screen that is taller than the window counts as here while it fills it.
    const { top, bottom } = places[i];
    const d = Math.max(-1, Math.min(1, (top > 0 ? top : Math.min(0, bottom - height)) / height));
    if (Math.abs(d) < .5) current = i;
    move(s, d);
  });
  if (current !== home.current) {
    home.current = current;
    $("settings-open").hidden = current !== 0;
    home.screens.forEach(({ dot }, i) => dot.setAttribute("aria-current", i === current));
  }
}

const scheduleHome = () => { home.frame ||= requestAnimationFrame(updateHome); };

function setupHome() {
  $("home").addEventListener("scroll", scheduleHome, { passive: true });
  addEventListener("resize", scheduleHome);
  $("home").addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse" || calm.matches) return;
    $("home").style.setProperty("--mx", (e.clientX / innerWidth * 2 - 1).toFixed(3));
    $("home").style.setProperty("--my", (e.clientY / innerHeight * 2 - 1).toFixed(3));
  });
}
