"""The user's images over HTTP, with the app's folder in tmp_path."""

import io
import json
import os
import threading
import time
from http.client import HTTPConnection

import numpy as np
import pytest
from PIL import Image

from webgui import user_images
from webgui.server import make_server


def image(seed=0, format="PNG", shape=(40, 60, 3)):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)).save(buf, format)
    return buf.getvalue()


@pytest.fixture
def home(tmp_path):
    (tmp_path / "home").mkdir()
    return tmp_path / "home"


@pytest.fixture
def data(home):
    return home.parent / "data" / "image-processes"


@pytest.fixture
def ask(home):
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(method, path, body=None):
        connection = HTTPConnection("127.0.0.1", server.server_address[1])
        connection.request(method, path, json.dumps(body) if isinstance(body, dict) else body)
        reply = connection.getresponse()
        content = reply.read()
        return reply.status, json.loads(content) if reply.headers["Content-Type"] == "application/json" else content
    yield send
    server.shutdown()
    server.server_close()


@pytest.fixture
def add(ask):
    return lambda path: ask("POST", "/api/user-images", {"path": str(path)})


def names(ask):
    return [e["name"] for e in ask("GET", "/api/user-images")[1]["images"]]


def files_below(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file())


def test_remembers_the_path_and_no_copy(ask, add, home, data):
    photo = home / ("Çiçek '1'.png" if os.name == "nt" else 'Çiçek "1".png')
    photo.write_bytes(image())
    assert ask("GET", "/api/user-images") == (200, {"images": []})
    status, entry = add(photo)
    assert status == 200 and entry["kind"] == "path" and entry["path"] == str(photo) and entry["name"] == photo.name
    assert ask("GET", f"/api/user-images/{entry['key']}") == (200, image())
    assert files_below(data) == [data / "user_images.json"]
    assert ask("GET", "/api/user-images")[1]["images"] == [entry]
    assert Image.open(io.BytesIO(__import__("base64").b64decode(entry["thumb"].split(",")[1]))).size == (60, 40)

    photo.write_bytes(image(1))  # it is read from its place each time
    assert ask("GET", f"/api/user-images/{entry['key']}") == (200, image(1))
    assert ask("GET", "/api/user-images")[1]["images"][0]["thumb"] != entry["thumb"]
    assert ask("DELETE", f"/api/user-images/{entry['key']}")[0] == 200
    assert photo.exists() and names(ask) == []


def test_picked_again_moves_to_the_front(ask, add, home, link):
    for name in "ab":
        (home / f"{name}.png").write_bytes(image())
        assert add(home / f"{name}.png")[0] == 200
    assert names(ask) == ["b.png", "a.png"]
    link(home / "link.png", home / "a.png")
    add(home / "link.png")
    assert names(ask) == ["link.png", "b.png"]


def test_moved_and_changed_files(ask, add, home):
    photo = home / "a.png"
    photo.write_bytes(image())
    key = add(photo)[1]["key"]
    photo.write_text("password: 1234")
    status, reply = ask("GET", f"/api/user-images/{key}")
    assert status == 400 and "image" in reply["error"]
    photo.rename(home / "b.png")
    assert ask("GET", f"/api/user-images/{key}") == (404, {"error": "This file was moved or deleted."})
    assert ask("GET", "/api/user-images")[1]["images"][0]["available"] is False
    assert ask("DELETE", f"/api/user-images/{key}")[0] == 200


def test_refuses_what_is_no_image(ask, add, home, monkeypatch):
    if hasattr(os, "mkfifo"):
        os.mkfifo(home / "fifo.png")
    (home / "text.png").write_text("secret")
    (home / "cut.jpg").write_bytes(image(format="JPEG")[:900])
    (home / "photo.heic").write_bytes(b"\0\0\0\x18ftypheic" + b"\0" * 50)
    (home / "icon.png").write_bytes(image(format="ICO"))
    (home / "folder.png").mkdir()
    for path in (*home.iterdir(), "/dev/zero", "/etc/passwd", "/proc/self/environ", "a.png", "../a.png", "", "\0",
                 "/" + "x" * 5000, "/" + "x" * 3000, "\\\\server\\share\\a.png"):
        status, reply = add(path)
        assert 400 <= status < 500 and "secret" not in reply["error"], path
    for body in (b"", b"[]", b"{}", b"\xff", b'{"path": 5}', b'{"path": null}', b"[" * 100000):
        assert ask("POST", "/api/user-images", body)[0] == 400
    assert names(ask) == []

    monkeypatch.setattr(user_images, "MAX_PIXELS", 100)
    (home / "a.png").write_bytes(image())
    assert "megapixels" in add(home / "a.png")[1]["error"]
    monkeypatch.setattr(user_images, "MAX_BODY_BYTES", 100)
    assert add(home / "a.png")[0] == 413


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs file permissions")
def test_no_permission(ask, add, home):
    (home / "a.png").write_bytes(image())
    (home / "a.png").chmod(0)
    assert add(home / "a.png")[0] == 403
    (home / "locked").mkdir(mode=0)
    status, reply = ask("POST", "/api/files", {"folder": str(home / "locked")})
    assert status == 403 and "permission" in reply["error"]


def test_folders(ask, add, home):
    for name in ("IMG_10.JPG", "IMG_2.jpg", ".hidden.png", "notes.txt", "x.heic"):
        (home / name).write_bytes(image())
    for name in ("Resimler", ".config", "a.png"):
        (home / name).mkdir()
    if os.name != "nt":  # there, making links needs a right
        (home / "broken.png").symlink_to(home / "nowhere")
    (home / "odd\udcff.png".encode("utf-8", "surrogateescape").decode("utf-8", "surrogateescape")).write_bytes(image())
    status, reply = ask("POST", "/api/files", {"folder": None})
    assert status == 200 and reply["folder"] == str(home) and reply["parent"] == str(home.parent)
    assert [f["name"] for f in reply["folders"]] == ["a.png", "Resimler"]
    assert [f["name"] for f in reply["images"]] == ["IMG_2.jpg", "IMG_10.JPG", "odd\udcff.png", "x.heic"]
    status, entry = ask("POST", "/api/user-images", {"path": reply["images"][2]["path"]})
    assert status == 200 and ask("GET", f"/api/user-images/{entry['key']}")[1] == image()

    top = ask("POST", "/api/files", {"folder": home.anchor})[1]
    assert top["parent"] == ("" if os.name == "nt" else None)  # above a drive is the list of drives
    assert ask("POST", "/api/files", {"folder": str(home / "gone")})[0] == 404
    for folder in ("", "relative", 5, "\0", "//"):
        assert ask("POST", "/api/files", {"folder": folder})[0] in (200, 400)

    (home / "Resimler" / "a.png").write_bytes(image())
    add(home / "Resimler" / "a.png")
    assert ask("POST", "/api/files", {"folder": None})[1]["folder"] == str(home / "Resimler")


def test_windows_paths(monkeypatch):
    import ntpath
    monkeypatch.setattr(user_images, "WINDOWS", True)
    monkeypatch.setattr(user_images.os, "path", ntpath)
    assert user_images._checked_path("C:/Users/a/../b.png") == "C:\\Users\\b.png"
    for path in ("\\\\server\\a.png", "//server/share/a.png", "\\\\?\\C:\\a.png", "\\\\.\\C:", "\\a.png", "C:a.png",
                 "C:\\a.png:stream"):
        with pytest.raises(user_images.RequestError):
            user_images._checked_path(path)


@pytest.mark.parametrize("content", [b"", b"{", b"\xff\xfe", b"[]", b'{"images": 5}', b"[" * 100000])
def test_damaged_list(ask, add, home, data, content):
    (data / "images").mkdir(parents=True)
    old = time.time() - 10**6
    copy = data / "images" / ("c" + "0" * 32)
    copy.write_bytes(b"x")
    os.utime(copy, (old, old))
    (data / "user_images.json").write_bytes(content)
    assert names(ask) == []
    (home / "a.png").write_bytes(image())
    assert add(home / "a.png")[0] == 200
    assert names(ask) == ["a.png"] and copy.exists()
    assert (data / "user_images.damaged.json").read_bytes() == content


def test_damaged_entries_are_left_out(ask, data, home):
    (home / "a.png").write_bytes(image())
    good = {"key": "p" + "1" * 32, "name": "a.png", "path": str(home / "a.png")}
    bad = [5, None, {}, {**good, "key": "../../x"}, {**good, "key": "c../" + "1" * 29}, {**good, "name": 5},
           {**good, "key": "p" + "2" * 32, "path": "relative"}, good]
    data.mkdir(parents=True)
    (data / "user_images.json").write_text(json.dumps({"folder": ["x"], "images": [good, *bad]}))
    assert names(ask) == ["a.png"]
    assert ask("POST", "/api/files", {"folder": None})[1]["folder"] == str(home)


def test_unreadable_list_is_never_replaced(ask, add, home, data):
    (data / "user_images.json").mkdir(parents=True)
    (home / "a.png").write_bytes(image())
    assert ask("GET", "/api/user-images")[0] == 500
    assert add(home / "a.png")[0] == 500
    assert ask("GET", "/api/config")[0] == 200


def test_app_folder_cannot_be_made(ask, add, home, data):
    data.parent.write_text("in the way")
    (home / "a.png").write_bytes(image())
    assert add(home / "a.png")[0] in (500, 507)


def test_adding_at_the_same_time(ask, add, home):
    for n in range(8):
        (home / f"{n}.png").write_bytes(image(n))
    threads = [threading.Thread(target=add, args=(home / f"{n}.png",)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(names(ask)) == [f"{n}.png" for n in range(8)]


def restore(ask, *items):
    return ask("POST", "/api/user-images/list", {"images": list(items)})


def test_restore(ask, add, home, data):
    (home / "here.png").write_bytes(image())
    (home / "old.png").write_bytes(image(5))
    add(home / "old.png")
    items = [{"name": "gone.png", "path": str(home / "gone.png")}, {"name": "x", "path": str(home / "here.png")}]
    assert restore(ask, *items) == (200, {"missing": [0]})
    assert names(ask) == ["old.png"]  # nothing has changed yet

    status, copy = ask("POST", "/api/user-images/copies", image(1))
    assert status == 200 and names(ask) == ["old.png"]
    items[0] |= copy
    assert restore(ask, *items) == (200, {"missing": []})
    first, second = ask("GET", "/api/user-images")[1]["images"]
    assert (first["name"], first["kind"], first["path"]) == ("gone.png", "restored", str(home / "gone.png"))
    assert (second["name"], second["kind"]) == ("here.png", "path")
    assert ask("GET", f"/api/user-images/{first['key']}")[1] == image(1)
    assert restore(ask, items[0], items[0]) == (200, {"missing": []}) and len(names(ask)) == 1

    (home / "gone.png").write_bytes(image(1))  # picked again: the copy is not needed
    add(home / "gone.png")
    assert [e["kind"] for e in ask("GET", "/api/user-images")[1]["images"]] == ["path"]
    assert not files_below(data / "images")
    assert restore(ask) == (200, {"missing": []}) and names(ask) == [] and (home / "gone.png").exists()


def test_copies_are_cleaned_up(ask, data):
    old, new, orphan = (ask("POST", "/api/user-images/copies", image(n))[1] for n in range(3))
    assert restore(ask, {"name": "a", **old}) == (200, {"missing": []})
    other = data / "images" / "family.png"  # not made by the app
    other.write_bytes(b"x")
    past = time.time() - 10**6
    os.utime(data / "images" / orphan["copy"], (past, past))
    os.utime(other, (past, past))
    assert restore(ask, {"name": "b", **new}) == (200, {"missing": []})
    assert files_below(data / "images") == sorted([data / "images" / new["copy"], other])
    assert ask("DELETE", f"/api/user-images/{new['copy']}")[0] == 200
    assert files_below(data / "images") == [other]


def test_restoring_hostile_lists(ask, home, data):
    (home / "secret.txt").write_text("secret")
    kept = ask("POST", "/api/user-images/copies", image())[1]
    restore(ask, {"name": "kept.png", **kept})
    for item in ({"path": str(home / "secret.txt")}, {"path": ["x"], "copy": "../../home/secret.txt"}, {"copy": 5},
                 {"copy": "c" + "0" * 32}, {"path": "\\\\server\\a.png"}, {"path": "/dev/zero"}):
        assert restore(ask, item) == (200, {"missing": [0]})
    for body in ({"images": 5}, {"images": [5]}, {}, {"images": [{}] * 1001}):
        assert ask("POST", "/api/user-images/list", body)[0] == 400
    for body in (b"", b"text", b"<svg xmlns='http://www.w3.org/2000/svg'/>", image(format="PNG")[:500]):
        assert ask("POST", "/api/user-images/copies", body)[0] == 400
    assert names(ask) == ["kept.png"]
    assert restore(ask, {**kept, "name": "../..\\a\n.png", "thumb": "javascript:1", "path": "x" * 5000}) == (200, {"missing": []})
    entry = ask("GET", "/api/user-images")[1]["images"][0]
    assert (entry["name"], entry["thumb"], entry["path"]) == ("a.png", "", "")


def test_failed_restore_keeps_the_old_list(ask, monkeypatch):
    kept, other = (ask("POST", "/api/user-images/copies", image(n))[1] for n in range(2))
    restore(ask, {"name": "kept.png", **kept})

    def full(*args):
        raise OSError("No space left on device")
    with monkeypatch.context() as patch:
        patch.setattr(user_images.os, "replace", full)
        assert restore(ask, {"name": "b", **other})[0] == 507
    assert names(ask) == ["kept.png"]
    assert ask("GET", f"/api/user-images/{kept['copy']}")[1] == image()


@pytest.mark.parametrize("method, path", [
    ("GET", "/api/files"), ("GET", "/api/user-images/../../etc/passwd"), ("GET", "/api/user-images/x"),
    ("DELETE", "/api/user-images"), ("DELETE", "/api/user-images/..%2fx"), ("POST", "/api/files/x"),
    ("GET", "/api/user-images/" + "p" + "0" * 32),
])
def test_unknown_addresses(ask, method, path):
    assert ask(method, path, b"{}" if method == "POST" else None)[0] == 404
