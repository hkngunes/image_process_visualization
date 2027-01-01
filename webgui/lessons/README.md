# Writing a lesson

One file per algorithm and level: `webgui/lessons/<id>/{intro,advanced,professional}.html`.
`lab` holds the lessons about image processing in general, without the details of single algorithms.
They introduce the whole subject, so they are about three times as long as the others: 10 to 13, 11 to 14 and 14 to 18
sections, up to 14 figures, and at least 1550, 2200 and 3050 English words. All three levels cover the history, what an
image is, why it is processed, and processing for people and for other algorithms. `intro` is for somebody who knows
nothing about computers, `advanced` for a student of computer engineering who is new to images, `professional` for
somebody who has worked with images before.
`canny/intro.html` is the example to follow. `webgui/static/lesson.js` shows the lessons.

## Voice

A good teacher talking to one student. One idea per section, each leading to the
next. Short sentences, everyday words, an example before its name. Explain every
technical term where it first appears. Never complex, at no level. No filler, no
praise, no "in this lesson we will", no long dashes. Say only what is true of the
code in `<id>/`; read it first, and take every number from a real run or a
calculation you checked.

| Level | For whom | Content | Sections | Words per language |
|---|---|---|---|---|
| `intro` | knows nothing about images | the idea, one analogy, what it is good for. No formulas | 5 to 7 | 300 to 750 |
| `advanced` | has used the app, school mathematics | the steps, a small example worked out with numbers, what each parameter does, when it fails | 6 to 8 | 500 to 1000 |
| `professional` | will build with it | the formulas with each symbol explained, why it is designed so, cost and speed, choices made in our code, borders and special cases, variants and alternatives | 6 to 9 | 650 to 1250 |

Each level stands on its own and does not repeat the pictures of another.

## Languages

Each text comes twice, as neighbours with `lang="en"` and then `lang="tr"`. Write the Turkish
as a Turkish teacher would say it ("sen" form), not word for word. Names of parameters
are those in the app (`webgui/algorithms/<id>.py`, Turkish in `webgui/static/turkish.js`). `alt`,
`aria-label` and `data-label` hold both as `English | Türkçe`. Numbers, code, formulas and
drawings have no `lang` and appear once. Use a decimal point in both languages.

## Elements

The file is well-formed XML: close every tag (`<img/>`, `<br/>`), write `&amp;` and `&lt;`.
No `style`, `script`, links or other classes than these.

- `<article>` holds `h1`, `p.lead`, then `<section>`s. Each section starts with its `h2`.
  The last one is "Check yourself" with 2 or 3 `<details>` questions and `ul.recap`.
- Text: `p ul ol li b i code var sub sup br`, `h3`.
- `<aside>`: an analogy, hint or warning. At most two per lesson.
- `<p class="formula">`: a formula on its own line, with `var sub sup`. `<pre>`: a few lines of code.
- `<figure>` with a `figcaption` that says what to notice:
  - one `img`, or two to four side by side with `class="row"`
  - `class="compare"`: two `img` of the same size with a line to drag
  - `class="slides"`: two to six `img` with `data-label`, chosen with a slider
  - `<table class="pixels">`: gray values, each cell shaded by its number (0 to 255). `class="plain"`
    instead for other numbers. `td.mark` outlines a cell. At most 9 columns
  - `<table class="data">`: a small comparison with `th`
  - `<svg viewBox="0 0 360 H" role="img" aria-label="...">`: the width is always 360, so that it is readable
    on a phone. Classes: `line` `thin` `hotline` `coolline` (strokes), `hot` `cool` `fill` `panel`
    (areas), `dash`, and for `text`: `small` `mid` `end` `onhot`. `hot` is the colour of the level.
    `fill="#808080"` only for the colour of a pixel, with text on it in `onlight` or `ondark`. There is a
    light and a dark theme, so captions should not name the colour of a class.
- Pictures of `img`: `data-demo`, `data-run` or `data-figure`, see `webgui/lessons.py`. Add
  `class="pixels"` when single pixels should be seen. Use `figures.py` for real steps in between,
  such as a gradient or a histogram: functions without arguments that return uint8 arrays, gray or RGB, at
  most 640 pixels on a side. No text in pictures.

Two to five figures per lesson, each because it explains something better than words.

## Checking

    .venv/bin/python -m pytest -q webgui/test_lessons.py -k <id>
