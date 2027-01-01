import numpy as np
import pytest
from PIL import Image

from visualize import compare, find_images, grid, to_display
from visualize.visualize import load_image, main


def _save(tmp_path, name, arr):
    path = tmp_path / name
    Image.fromarray(arr).save(path)
    return path


def test_to_display_stretches_16bit_and_float():
    a16 = np.linspace(1000, 3000, 64 * 64).reshape(64, 64).astype(np.uint16)
    out = to_display(a16)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    f = np.full((8, 8), np.nan)
    assert to_display(f).dtype == np.uint8
    assert to_display(np.zeros((8, 8), np.float32), "jet").shape == (8, 8, 3)


def test_grid_from_folder(tmp_path):
    rng = np.random.default_rng(0)
    _save(tmp_path, "a.png", rng.integers(0, 255, (40, 60), dtype=np.uint8))
    _save(tmp_path, "b.png", rng.integers(0, 255, (40, 60, 3), dtype=np.uint8))
    (tmp_path / "notes.txt").write_text("not an image")
    files = find_images([tmp_path])
    assert [f.name for f in files] == ["a.png", "b.png"]
    img = grid(files, max_width=400)
    assert img.width <= 400 and img.mode == "RGB"


def test_compare_with_diff_and_hist():
    a = np.zeros((32, 32), np.uint8)
    b = np.full((32, 32), 100, np.uint8)
    img = compare([a, b], labels=["a", "b"], diff=True, hist=True, max_width=600)
    assert img.width <= 600


def test_cli_apply_clahe(tmp_path):
    src = _save(tmp_path, "in.png", np.random.default_rng(1).integers(90, 140, (64, 64), dtype=np.uint8))
    out = tmp_path / "cmp.png"
    main(["compare", str(src), "--apply", "clahe", "--diff", "--hist", "-o", str(out)])
    assert Image.open(out).size[0] > 0


def test_cli_apply_histogram_matching(tmp_path):
    rng = np.random.default_rng(1)
    src = _save(tmp_path, "in.png", rng.integers(0, 90, (64, 64, 3), dtype=np.uint8))
    target = _save(tmp_path, "target.png", rng.integers(90, 255, (32, 48, 3), dtype=np.uint8))
    out = tmp_path / "cmp.png"
    args = ["compare", str(src), "--apply", "histogram_matching", "-o", str(out)]
    main([*args, "--target", str(target)])
    assert Image.open(out).size[0] > 0
    with pytest.raises(SystemExit):
        main(args)


def test_cli_apply_rejects_unknown_names(tmp_path, capsys):
    src = _save(tmp_path, "in.png", np.zeros((8, 8), np.uint8))
    with pytest.raises(SystemExit):
        main(["compare", str(src), "--apply", "nope"])
    assert "clahe" in capsys.readouterr().err


def test_set_works_for_every_algorithm(tmp_path, capsys):
    src = _save(tmp_path, "in.png", np.random.default_rng(1).integers(90, 140, (64, 64), dtype=np.uint8))
    target = _save(tmp_path, "target.png", np.random.default_rng(2).integers(0, 255, (64, 64), dtype=np.uint8))

    def run(*args):
        main(["compare", str(src), *args, "-o", str(tmp_path / "out.png")])
        return (tmp_path / "out.png").read_bytes()

    clahe = ("--apply", "clahe")
    assert run(*clahe, "--set", "clip_limit=8") != run(*clahe)
    assert run(*clahe, "--set", "clip_limit=8.0") == run(*clahe, "--clip-limit", "8")
    run(*clahe, "--clip-limit", "3.33", "--grid", "3", "20")
    matching = ("--apply", "histogram_matching", "--target", str(target))
    assert run(*matching, "--set", "strength=0.5") == run(*matching, "--strength", "0.5") != run(*matching)
    for wrong in (("--set", "nonsense=8"), ("--strength", "0.5")):
        with pytest.raises(SystemExit):
            run(*clahe, *wrong)
    assert "--strength is only for histogram_matching" in capsys.readouterr().err


@pytest.mark.parametrize("options", [{}, {"diff": True}, {"hist": True}, {"diff": True, "hist": True}])
def test_labels_have_to_fit(options):
    images = [np.zeros((8, 8), np.uint8)] * 2
    for labels in (["one"], ["one", "two", "three"]):
        with pytest.raises(ValueError, match="labels for 2 images"):
            compare(images, labels=labels, **options)
    with pytest.raises(ValueError):
        grid(images, labels=["one"])


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_transparent_parts_are_white(tmp_path, mode):
    img = Image.new("RGBA", (4, 2), (0, 0, 0, 0))
    img.putpixel((0, 0), (0, 0, 0, 255))
    img.convert(mode).save(tmp_path / "logo.png")
    shown = load_image(tmp_path / "logo.png")
    assert (shown[0, 0] == 0).all() and (shown[1] == 255).all()
