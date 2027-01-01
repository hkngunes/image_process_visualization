"""Keeping backups in the app's folder. See backups.py."""

import io
import json
import os
import re
import threading
import zipfile
from http.client import HTTPConnection
from urllib.parse import quote

import pytest

from webgui import backups
from webgui.server import make_server

OTHER = "backup_20270101_120000_0123abcd.zip"  # a possible name


def make_zip(name="manifest.json", content="{}"):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as new:
        new.writestr(name, content)
    return file.getvalue()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr("sys.platform", "linux")
    return tmp_path / "data" / "image-processes" / "backups"


@pytest.fixture
def ask(folder):
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(method, path="", body=None, headers={}):
        connection = HTTPConnection("127.0.0.1", server.server_address[1])
        connection.request(method, f"/api/backups{path}", body, headers)
        reply = connection.getresponse()
        content = reply.read()
        return reply.status, json.loads(content) if reply.headers["Content-Type"] == "application/json" else content
    yield send
    server.shutdown()
    server.server_close()


def test_save_list_get_delete(ask, folder):
    assert ask("GET") == (200, {"folder": str(folder), "backups": []})
    assert not folder.exists()  # looking makes nothing
    first, second = make_zip(), make_zip(content="[1]")
    _, own = ask("POST", body=first)
    _, automatic = ask("POST", "?automatic=1", second)
    assert (own["automatic"], automatic["automatic"]) == (False, True)
    assert own["size"] == len(first)
    listed = ask("GET")[1]["backups"]
    assert sorted(listed, key=str) == sorted([own, automatic], key=str)
    assert sorted(p.name for p in folder.iterdir()) == sorted([own["name"], automatic["name"]])
    assert ask("GET", f"/{own['name']}") == (200, first)
    assert ask("DELETE", f"/{own['name']}") == (200, {})
    assert ask("GET", f"/{own['name']}")[0] == ask("DELETE", f"/{own['name']}")[0] == 404
    assert ask("GET")[1]["backups"] == [automatic]


def test_order_and_time(ask, folder):
    folder.mkdir(parents=True)
    names = ["automatic_20270101_000000_ffffffff.zip", "backup_20261231_235959_00000000.zip", "backup_19700101_000001_00000000.zip"]
    for name in reversed(names):
        (folder / name).write_bytes(b"x")
    listed = ask("GET")[1]["backups"]
    assert [b["name"] for b in listed] == names
    assert listed[-1]["time"] == 1000


@pytest.mark.parametrize("name", [
    "../secret.zip", "..%2fsecret.zip", "%2e%2e/secret.zip", "%2e%2e%2fsecret.zip", "..\\secret.zip", "..%5csecret.zip",
    "/secret.zip", "%2fsecret.zip", "..", ".", "%00", f"{OTHER}%00", f"{OTHER}%0a", f"./{OTHER}", f"../backups/{OTHER}",
    f"{OTHER}/..", "secret.zip", ".new-1", OTHER.replace("2", quote("٢")),
    OTHER.replace("backup", "%62ackup"), OTHER.upper(), "backup_20271399_120000_0123abcd.zip",
])
def test_other_names_are_refused(ask, folder, name):
    folder.mkdir(parents=True)
    files = [folder.parent / "secret.zip", folder / "secret.zip", folder / ".new-1", folder / OTHER,
             folder / "backup_20271399_120000_0123abcd.zip"]
    for file in files:
        file.write_bytes(b"secret")
    for method in ("GET", "DELETE"):
        assert ask(method, f"/{name}")[0] == 404
    assert all(file.exists() for file in files)


def test_posting_to_a_name(ask, folder):
    assert ask("POST", f"/{OTHER}", make_zip())[0] == 404
    assert not folder.exists()


def test_foreign_files_are_ignored(ask, folder, tmp_path):
    folder.mkdir(parents=True)
    (folder / "holiday.zip").write_bytes(make_zip())
    (folder / f"{OTHER}.part").write_bytes(b"")
    (folder / OTHER).mkdir()
    secret = tmp_path / "secret"
    secret.write_bytes(b"secret")
    link = folder / OTHER.replace("0123", "4567")
    link.symlink_to(secret)
    assert ask("GET")[1]["backups"] == []
    for name in (OTHER, link.name):
        assert ask("GET", f"/{name}")[0] == ask("DELETE", f"/{name}")[0] == 404
    assert link.is_symlink() and secret.read_bytes() == b"secret" and len(list(folder.iterdir())) == 4


@pytest.mark.parametrize("method, path, body", [("GET", "", None), ("POST", "", make_zip()), ("DELETE", f"/{OTHER}", None), ("GET", f"/{OTHER}", None)])
def test_folder_that_leads_out(ask, folder, tmp_path, method, path, body):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / OTHER).write_bytes(b"secret")
    folder.parent.mkdir(parents=True)
    folder.symlink_to(outside)
    assert ask(method, path, body)[0] == 403
    assert [p.name for p in outside.iterdir()] == [OTHER]


def test_linked_data_folder(ask, folder, tmp_path):
    """The whole data folder may be on another disk."""
    (tmp_path / "disk").mkdir()
    (tmp_path / "data").symlink_to(tmp_path / "disk")
    assert ask("POST", body=make_zip())[0] == 200
    assert len(ask("GET")[1]["backups"]) == 1


@pytest.mark.parametrize("body", [b"", b"no zip", make_zip("other.json"), make_zip()[:-5], b"PK\x05\x06" + b"\xff" * 18])
def test_only_backups_are_kept(ask, folder, body):
    status, reply = ask("POST", body=body)
    assert (status, reply["error"]) == (400, "This file is damaged or is not a backup.")
    assert not folder.exists()


def test_size_limit(ask, folder, monkeypatch):
    status, reply = ask("POST", headers={"Content-Length": str(backups.MAX_BODY_BYTES + 1)})
    assert (status, reply["error"]) == (413, "Backups can be up to 300 MB.")
    monkeypatch.setattr(backups, "MAX_BODY_BYTES", 50)
    assert ask("POST", headers={"Content-Length": "51"})[0] == 413
    assert not folder.exists()


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_failed_writing_leaves_nothing(ask, folder, monkeypatch, step):
    kept = ask("POST", body=make_zip())[1]

    def full(*_):
        assert len(list(folder.glob(".new-*"))) == 1  # written beside the others, under another name
        assert ask("GET")[1]["backups"] == [kept]
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, step, full)
    status, reply = ask("POST", body=make_zip())
    assert status == 507 and "disk" in reply["error"]
    assert [p.name for p in folder.iterdir()] == [kept["name"]]


def test_same_limit_in_the_page():
    code = (backups.Path(backups.__file__).parent / "static" / "zip.js").read_text()
    assert int(re.search(r"bytes: (\d+) \* 2 \*\* 20", code)[1]) * 2**20 == backups.MAX_BODY_BYTES
