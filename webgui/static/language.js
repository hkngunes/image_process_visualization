"use strict";

/* The language of the page. The code is written in English, and turkish.js has
   the translations. t() translates texts of the page itself, ta() those that
   come from Python: titles, hints and the tracker's captions.

   In the tables {} stands for any text, such as a number. The translation uses
   {} in the same order, or {0}, {1} to change it. */
const LANGUAGES = { en: "English", tr: "Türkçe" };
const TABLES = { tr: TURKISH };
const LANGUAGE_KEY = "image-algorithms/language";

function preferredLanguage() {
  let saved = null;
  try { saved = localStorage.getItem(LANGUAGE_KEY); } catch { /* storage is blocked */ }
  if (Object.hasOwn(LANGUAGES, saved ?? "")) return saved;
  const known = navigator.languages.map((tag) => tag.split("-")[0]).find((code) => Object.hasOwn(LANGUAGES, code));
  return known || "en";
}

let language = preferredLanguage();

const patterns = new Map();  // table -> its entries with {}, the most specific first
function patternsOf(table) {
  if (!patterns.has(table)) {
    patterns.set(table, Object.entries(table).filter(([from]) => from.includes("{}")).map(([from, to]) => {
      const literal = from.split("{}").map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
      return { to, length: from.replaceAll("{}", "").length, regex: new RegExp(`^${literal.join("(.+?)")}$`, "s") };
    }).sort((a, b) => b.length - a.length));
  }
  return patterns.get(table);
}

/* The translation, or null. inner translates what {} stood for; null rejects the entry. */
function lookUp(table, text, inner) {
  if (Object.hasOwn(table, text)) return table[text];
  for (const { regex, to } of patternsOf(table)) {
    const values = regex.exec(text)?.slice(1).map(inner);
    if (!values || values.includes(null)) continue;
    let next = 0;
    return to.replace(/\{(\d*)\}/g, (_, n) => values[n === "" ? next++ : n]);
  }
  return null;
}

function t(text) {
  const table = TABLES[language]?.page;
  return (table && lookUp(table, text, (value) => value)) ?? text;
}

function ta(text) {
  const table = TABLES[language]?.algorithms;
  const inner = (value) => (/\p{L}{2}/u.test(value) ? lookUp(table, value, inner) : value);
  return (table && lookUp(table, text, inner)) ?? text;
}

/* The texts written in index.html, collected before the scripts add others. */
const pageTexts = [];
{
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (node.nodeType === Node.TEXT_NODE) {
      const text = node.data.trim();
      const { parentElement: parent, data } = node;
      if (!text || parent.tagName === "SCRIPT") continue;
      pageTexts.push(() => {
        const translated = data.replace(text, () => t(text));
        if (node.isConnected) node.data = translated;
        else parent.textContent = translated;  // a script has set this text since
      });
    } else {
      for (const name of ["aria-label", "title", "alt", "data-empty"]) {
        const text = node.getAttribute(name);
        if (text) pageTexts.push(() => node.setAttribute(name, t(text)));
      }
    }
  }
}

function translatePage() {
  document.documentElement.lang = language;
  for (const apply of pageTexts) apply();
}

function setLanguage(code) {
  language = code;
  try { localStorage.setItem(LANGUAGE_KEY, code); } catch { /* lasts until the page is closed */ }
  translatePage();
}

translatePage();
