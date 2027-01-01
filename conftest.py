"""For all tests."""

import pytest


@pytest.fixture(autouse=True)
def own_folders(tmp_path, monkeypatch):
    """No test may touch the real data of the app. Each system looks elsewhere for it (webgui/data_folder.py)."""
    for name in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "data"))
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))


@pytest.fixture
def link():
    """Makes a symbolic link, which Windows allows only to some users."""
    def make(path, target):
        try:
            path.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            pytest.skip("needs the right to make symbolic links")
    return make
