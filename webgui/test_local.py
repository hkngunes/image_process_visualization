"""Requests that reach the file system. See local.py."""

import json
import threading
from http.client import HTTPConnection

import pytest

from webgui.server import make_server


@pytest.fixture
def ask(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    server = make_server(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(method, path, body=None, headers={}):
        connection = HTTPConnection("127.0.0.1", server.server_address[1])
        connection.request(method, path, body, headers)
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read())
    yield send
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("headers", [
    {},
    {"Host": "localhost:9000", "Origin": "http://localhost:9000", "Sec-Fetch-Site": "same-origin"},  # a tunnel
    {"Host": "127.0.0.1", "Sec-Fetch-Site": "none"},
    {"Host": "[::1]:8000"},
])
def test_own_page(ask, headers):
    assert ask("GET", "/api/local", headers=headers) == (200, {"local": True})


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example:8000"},
    {"Host": "localhost.evil.example"},
    {"Host": "evil@[localhost"},
    {"Host": ""},
    {"Host": "localhost:8000", "Origin": "http://evil.example"},
    {"Host": "localhost:8000", "Origin": "http://localhost:3000"},
    {"Host": "localhost:8000", "Origin": "null"},
    {"Host": "localhost:8000", "Sec-Fetch-Site": "cross-site"},
    {"Host": "localhost:8000", "Sec-Fetch-Site": "same-site"},
])
@pytest.mark.parametrize("method, path", [
    ("GET", "/api/local"), ("GET", "/api/files"), ("GET", "/api/user-images"), ("GET", "/api/backups"),
    ("POST", "/api/user-images"), ("POST", "/api/backups"), ("DELETE", "/api/user-images/x"), ("DELETE", "/api/backups/x"),
])
def test_other_sites_are_refused(ask, method, path, headers):
    assert ask(method, path, headers=headers)[0] == 403
