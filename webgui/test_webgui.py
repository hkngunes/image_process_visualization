import base64
import hashlib
import importlib
import io
import json
import re
import socket
import subprocess
import sys
import threading
import zipfile
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pytest
from PIL import Image

from clahe import clahe
from histogram_matching import match_histogram
from webgui import __version__
from webgui.algorithms import ALGORITHMS, FAILED
from webgui.tracker import assigned_names, executable_lines, highlight, record, replay
from webgui.api import FORMATS, HERE, MAX_UPLOAD_BYTES, decode_image, describe_state, describe_value
from webgui.build import build
from webgui.server import make_server

CLAHE, HISTOGRAM_MATCHING = ALGORITHMS["clahe"], ALGORITHMS["histogram_matching"]
PARAMS = {"clip_limit": 2.0, "grid_rows": 3, "grid_cols": 4}


def _image(shape=(50, 70), seed=0):
    return np.random.default_rng(seed).integers(90, 150, shape, dtype=np.uint8)


def _state(image, step, params=PARAMS):
    return replay(CLAHE.source, lambda: CLAHE.run({"image": image}, params), step,
                  lambda s: describe_state(CLAHE, {"image": image}, s))


@pytest.fixture(scope="module")
def url():
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("shape", [(50, 70), (50, 70, 3), (5, 3)])
def test_every_step_can_be_shown(shape):
    image = _image(shape)
    trace = record(CLAHE.source, lambda: CLAHE.run({"image": image}, PARAMS))
    for step, line in enumerate(trace["lines"]):
        state = _state(image, step)
        json.dumps(state)
        assert state["line"] == line
        assert len(state["stack"]) == trace["depths"][step]


def test_last_step_returns_the_real_output():
    image = _image((50, 70, 3))
    n = len(record(CLAHE.source, lambda: CLAHE.run({"image": image}, PARAMS))["lines"])
    value = replay(CLAHE.source, lambda: CLAHE.run({"image": image}, PARAMS), n - 1, lambda s: s.value)
    np.testing.assert_array_equal(value, clahe(image, 2.0, (3, 4)))
    with pytest.raises(IndexError):
        _state(image, n)


def test_tiles_fill_in_order():
    image = _image()
    trace = record(CLAHE.source, lambda: CLAHE.run({"image": image}, PARAMS))
    captions = [_state(image, s)["caption"] for s in range(len(trace["lines"]))]
    done = [int(c.split()[0]) for c in captions if "tiles mapped," in c and c[0].isdigit()]
    assert done == sorted(done) and set(done) == set(range(12))


@pytest.mark.parametrize("mode", ["rgb", "luma"])
@pytest.mark.parametrize("shape", [(50, 70), (50, 70, 3)])
def test_matching_steps_can_be_shown(shape, mode):
    alg = HISTOGRAM_MATCHING
    images = {"image": _image(shape), "target": _image((30, 40, 3), seed=1) // 2}
    run = lambda: alg.run(images, {"mode": mode, "strength": 0.5})
    total = len(record(alg.source, run)["lines"])
    for step in {*range(20), *range(20, total, 41), *range(total - 20, total)}:
        json.dumps(replay(alg.source, run, step, lambda s: describe_state(alg, images, s)))
    last = replay(alg.source, run, total - 1, lambda s: alg.view(images, s).image)
    np.testing.assert_array_equal(last, match_histogram(*images.values(), mode, 0.5))


def test_matching_view_settles_levels_from_dark_to_bright():
    alg = HISTOGRAM_MATCHING
    images = {"image": _image(), "target": _image(seed=1) // 2}
    run = lambda: alg.run(images, {"mode": "rgb", "strength": 1.0})
    lines = record(alg.source, run)["lines"]
    text = alg.source.read_text(encoding="utf-8").splitlines()
    line = 1 + next(i for i, t in enumerate(text) if t.strip() == "mapping[level] = match")
    at_level = [i for i, n in enumerate(lines) if n == line][120]
    view = replay(alg.source, run, at_level, lambda s: alg.view(images, s).image)
    source, final = images["image"], alg.run(images, {"mode": "rgb", "strength": 1.0})
    np.testing.assert_array_equal(view, np.where(source < 120, final, source))


def test_every_traced_line_can_hold_a_breakpoint():
    trace = record(CLAHE.source, lambda: CLAHE.run({"image": _image()}, PARAMS))
    assert set(trace["lines"]) <= set(executable_lines(CLAHE.source))


def test_assigned_names(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text("a, (b, *c) = f(\n    x)\nd[i] += 1\nfor k in y:\n    pass\ng(a)\n")
    assert assigned_names(source) == {1: ["a", "b", "c"], 2: ["a", "b", "c"], 3: ["d"], 4: ["k"]}


def test_pages(url):
    config = json.load(urlopen(f"{url}/api/config"))
    groups = config["groups"]
    assert config["version"] == __version__
    assert {"clahe", "histogram-matching"} <= {a["slug"] for g in groups for a in g["algorithms"]}
    home = urlopen(url)
    assert home.headers["Content-Type"].startswith("text/html")
    assert urlopen(f"{url}/histogram-matching").geturl().endswith("/#histogram-matching")
    for file in ("app.js", "backend.js", "style.css", "app.webmanifest", "icon-192.png"):
        assert urlopen(f"{url}/{file}").status == 200


def test_themes():
    css = re.sub(r"/\*.*?\*/", "", (HERE / "static" / "style.css").read_text(encoding="utf-8"), flags=re.S)
    blocks = {name: re.search(rf"^{re.escape(name)} \{{(.*?)^\s*\}}", css, re.M | re.S)[1]
              for name in (":root", ':root[data-theme="light"]', "#lesson", ':root[data-theme="light"] #lesson')}
    values = [dict(re.findall(r"(--[\w-]+): (.+?);", block)) for block in blocks.values()]
    dark, light, lesson, light_lesson = values
    same = {"--now-fill", "--on-now", "--mono"}  # in both themes
    assert set(dark) - set(light) == same and set(light) <= set(dark)
    assert set(lesson) - set(light_lesson) == {"--h", "--side", "--column", "--cut-line"}

    # All other rules use the variables, so that they work in both themes.
    for block in blocks.values():
        css = css.replace(block, "")
    assert set(re.findall(r":[^;{}]*(#[0-9a-f]{3,8})\b", css)) == {"#10130f"}  # text on a light pixel

    # Browsers that darken pages by themselves leave these alone.
    assert "color-scheme: only dark;" in blocks[":root"]
    assert "color-scheme: only light;" in blocks[':root[data-theme="light"]']

    script, page = ((HERE / "static" / name).read_text(encoding="utf-8") for name in ("theme.js", "index.html"))
    assert f'light ? "{light["--bg"]}" : "{dark["--bg"]}"' in script
    assert page.index('"theme-color"') < page.index("theme.js") < page.index("style.css")


def _thumb(value):
    url = describe_value("x", value)["thumb"]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))))


def test_masks_and_labels_can_be_seen():
    assert (_thumb(np.ones((9, 9), bool)) == 255).all() and (_thumb(np.zeros((9, 9), bool)) == 0).all()
    labels = np.arange(4).repeat(20).reshape(8, 10)
    assert _thumb(labels).max() == 255 and np.unique(_thumb(labels)).size == 4
    dark = np.full((9, 9), 3, np.uint8)  # an image, not labels
    dark[0] = 9
    assert (_thumb(dark) == dark).all()


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_transparent_parts_become_white(mode):
    img = Image.new("RGBA", (4, 2), (0, 0, 0, 0))
    img.putpixel((0, 0), (0, 0, 0, 255))
    file = io.BytesIO()
    img.convert(mode).save(file, "PNG")
    pixels, _ = decode_image(file)
    assert (pixels[0, 0] == 0).all() and (pixels[1] == 255).all()


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("id_", ALGORITHMS)
def test_command_lines_refuse_more_than_8_bits(id_, dtype, tmp_path, monkeypatch, capsys):
    source = tmp_path / "deep.tiff"
    Image.fromarray(np.arange(64, dtype=dtype).reshape(8, 8)).save(source)
    files = [str(source)] * len(ALGORITHMS[id_].inputs) + [str(tmp_path / "out.png")]
    monkeypatch.setattr(sys, "argv", [id_, *files])
    with pytest.raises(SystemExit):
        importlib.import_module(f"{id_}.{id_}").main()
    assert "8 bits" in capsys.readouterr().err and not (tmp_path / "out.png").exists()


def test_small_plots_keep_negative_values():
    values = np.zeros(640)
    values[3], values[200:] = -7, 2  # alone among zeros
    plot = describe_value("x", values)["plot"]
    assert len(plot) == 64 and min(plot) == -7 and max(plot) == 2


def test_unsharp_mask_counts_flat_rows():
    alg = ALGORITHMS["unsharp_mask"]
    image = np.zeros((80, 60), np.uint8)
    image[:30, 20:] = 200  # nothing changes in the rows below
    images, params = {"image": image}, {"amount": 2.0, "radius": 1.0, "threshold": 2}
    run = lambda: alg.run(images, params)
    captions = [replay(alg.source, run, step, lambda s: alg.view(images, s).caption)
                for step in range(len(record(alg.source, run)["lines"]))]
    for start in ("Input minus blur", "Difference added back"):
        rows = [int(re.search(r"row (\d+) of 80", c)[1]) for c in captions if c.startswith(start)]
        assert rows == sorted(rows) and set(range(2, 81, 2)) <= set(rows)


@pytest.mark.parametrize("id_", ALGORITHMS)
def test_commands_give_no_warning(id_):
    run = subprocess.run([sys.executable, "-m", id_, "--help"], capture_output=True, text=True, cwd=HERE.parent)
    assert run.returncode == 0 and not run.stderr and f"python -m {id_} " in run.stdout


@pytest.mark.parametrize("head, body, error", [
    ("POST /api/images HTTP/1.1\r\nContent-Length: abc", b"", "400"),
    ("POST /api/images HTTP/1.1\r\nContent-Length: -5", b"", "400"),
    ("POST /api/images HTTP/1.1\r\nTransfer-Encoding: chunked", b"1\r\nx\r\n0\r\n\r\n", "400"),
    ("POST /api/local HTTP/1.1\r\nContent-Length: 1", b"x", "413"),
    ("GET /lessons/canny/nothing.png HTTP/1.1", b"", "404"),
    ("GET /lessons/canny/demo.png HTTP/1.1", b"", "404"),
    ("GET /api/canny/run?image=demo_5&sigma=x HTTP/1.1", b"", "400"),
    ("GET /api/canny/state?image=demo_5&step=x HTTP/1.1", b"", "400"),
])
def test_malformed_requests_get_an_answer(url, head, body, error):
    address = urlsplit(url)
    with socket.create_connection((address.hostname, address.port), timeout=30) as connection:
        connection.sendall(f"{head}\r\nHost: {address.netloc}\r\nConnection: close\r\n\r\n".encode() + body)
        reply = connection.makefile("rb").read().decode()
    top, _, text = reply.partition("\r\n\r\n")
    assert top.split()[1] == error
    message = json.loads(text)["error"]
    assert message and "0 MB" not in message and "could not convert" not in message and "invalid literal" not in message


def test_too_large_upload(url):
    request = Request(f"{url}/api/images", data=b"x", headers={"Content-Length": MAX_UPLOAD_BYTES + 1})
    with pytest.raises(HTTPError) as err:
        urlopen(request)
    assert err.value.code == 413 and "30 MB" in json.load(err.value)["error"]


def test_browser_build(tmp_path):
    build(tmp_path / "site")
    site = tmp_path / "site"
    config = json.loads((site / "config.json").read_text(encoding="utf-8"))
    algorithms = [a for g in config["groups"] for a in g["algorithms"]]
    assert [a["id"] for a in algorithms] == ["lab", *ALGORITHMS]
    assert config["version"] == __version__
    demos = [d for a in algorithms for i in a["inputs"] for d in i["demos"]]
    files = [a[k] for a in algorithms for k in ("before", "after")] + [d[k] for d in demos for k in ("src", "thumb")]
    assert all((site / f).is_file() for f in files)
    assert 'data-python="browser"' in (site / "index.html").read_text(encoding="utf-8")

    # Everything is kept on the device, under the version it has now.
    code = (site / "sw.js").read_text(encoding="utf-8")
    kept = json.loads(code[code.index("{"):code.index("};") + 1])
    assert kept == {f.relative_to(site).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in site.rglob("*") if f.is_file() and f.name != "sw.js"}
    pyodide = [re.search(r'PYODIDE = "(.+?)"', (site / f).read_text(encoding="utf-8"))[1] for f in ("sw.js", "worker.js")]
    assert pyodide[0] == pyodide[1]

    # The objects behind the home page belong to groups that exist.
    home = (site / "home.js").read_text(encoding="utf-8")
    assert all((site / f"bg-{name}.webp").is_file() for name in re.findall(r'file: "(.+?)"', home))
    assert set(re.findall(r'^  "(.+?)": \{$', home, re.M)) == {g["title"] for g in config["groups"]}

    # File dates must not make it look new.
    with zipfile.ZipFile(site / "app.zip") as bundle:
        assert {entry.date_time[0] for entry in bundle.infolist()} == {1980}

    # The bundle has to work alone, as it does in the browser.
    zipfile.ZipFile(site / "app.zip").extractall(tmp_path / "app")
    code = ("from webgui.api import Api, ALGORITHMS; api = Api();"
            "r = api.handle('GET', 'api/canny/state?image=demo_5&step=100');"
            "print(len(ALGORITHMS), r.status)")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "app", capture_output=True, text=True)
    assert out.stdout.split() == [str(len(ALGORITHMS)), "200"], out.stderr


def test_matching_over_http(url):
    get = lambda path: np.asarray(Image.open(urlopen(f"{url}/api/{path}")))
    out = get("histogram_matching/run?image=demo_4&target=demo_3&mode=luma&strength=0.7")
    np.testing.assert_array_equal(out, match_histogram(get("images/demo_4"), get("images/demo_3"), "luma", 0.7))


@pytest.mark.parametrize("ending", FORMATS)
@pytest.mark.parametrize("path", ["canny/run?image=demo_5", "clahe/run?image=demo_5"])
def test_output_formats(url, path, ending):
    get = lambda query: Image.open(urlopen(f"{url}/api/{path}{query}"))
    image, expected = get(f"&format={ending}"), np.asarray(get(""), dtype=int)
    assert image.format == FORMATS[ending][0]
    same = np.asarray(image.convert("RGB" if expected.ndim == 3 else "L"), dtype=int)
    assert np.abs(same - expected).mean() < (8 if ending == "gif" else 2)


def test_demos_gain_contrast(url):
    for id_ in CLAHE.inputs[0].demos:
        before = np.asarray(Image.open(urlopen(f"{url}/api/images/{id_}")).convert("L"))
        after = np.asarray(Image.open(urlopen(f"{url}/api/clahe/run?image={id_}")).convert("L"))
        assert after.std() > before.std()


def test_upload_and_run(url):
    image = _image((40, 60, 3))
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "PNG")
    info = json.load(urlopen(f"{url}/api/images", data=buf.getvalue()))
    assert (info["width"], info["height"]) == (60, 40)
    q = f"image={info['id']}&clip_limit=4&grid_rows=2&grid_cols=5"
    out = np.asarray(Image.open(urlopen(f"{url}/api/clahe/run?{q}")))
    np.testing.assert_array_equal(out, clahe(image, 4.0, (2, 5)))


def test_enlarged_preview_has_all_the_data(url):
    moon = np.asarray(Image.open(urlopen(f"{url}/api/images/demo_2")))
    get = lambda name, step: json.load(
        urlopen(f"{url}/api/clahe/variable?image=demo_2&step={step}&name={name}"))
    picture = Image.open(urlopen(get("image", 0)["thumb"]))
    np.testing.assert_array_equal(np.asarray(picture), moon)

    trace = json.load(urlopen(f"{url}/api/clahe/trace?image=demo_2"))
    line = 1 + next(i for i, t in enumerate(CLAHE.source.read_text(encoding="utf-8").splitlines())
                    if t.strip() == "if clip_limit > 0:")
    expected = np.bincount(moon[:64, :64].ravel(), minlength=256)
    assert get("hist", trace["lines"].index(line))["plot"] == expected.tolist()


@pytest.mark.parametrize("path, data, status", [
    ("/api/images", b"not an image", 400),
    ("/api/clahe/run?image=missing", None, 404),
    ("/api/clahe/run?image=demo_2&grid_rows=0", None, 400),
    ("/api/clahe/run?image=demo_2&clip_limit=nan", None, 400),
    ("/api/clahe/state?image=demo_2&step=99999999", None, 400),
    ("/api/clahe/variable?image=demo_2&step=0&name=nope", None, 404),
    ("/api/histogram_matching/run?image=demo_4", None, 404),
    ("/api/histogram_matching/run?image=demo_4&target=demo_3&mode=hsv", None, 400),
    ("/api/clahe/run?image=demo_2&format=exe", None, 400),
    ("/../server.py", None, 404),
])
def test_bad_requests(url, path, data, status):
    with pytest.raises(HTTPError) as err:
        urlopen(url + path, data=data)
    assert err.value.code == status
    assert json.load(err.value)["error"]
