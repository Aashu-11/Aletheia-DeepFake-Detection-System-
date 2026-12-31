"""Decision rules, and regressions for faults confirmed in the original project."""
from types import SimpleNamespace

import numpy as np
import pytest

from aletheia import calibration, media
from aletheia.checks import face as face_check
from aletheia.checks import synthetic as synthetic_check
from aletheia.checks import voice as voice_check
from aletheia.detectors.voice import WindowScore

from .conftest import wav


def windows(*scores):
    return [WindowScore(i * 2.0, i * 2.0 + 4.04, 0.0, s) for i, s in enumerate(scores)]


@pytest.mark.parametrize(("score", "expected"), [(-3, "no_signals_found"), (0, "no_signals_found"), (1, "inconclusive"), (2, "signals_found"), (9, "signals_found")])
def test_band(score, expected):
    assert calibration.band("voice", score) == expected


def test_a_short_flagged_part_is_not_hidden_by_a_clean_file():
    result, _, regions = voice_check.decide(windows(-3, -3, 5, -3, -3, -3))
    assert result == "inconclusive"
    assert regions == [(4.0, 8.04, 5.0)]


def test_a_sustained_part_is_a_signal_even_in_a_long_clean_file():
    assert voice_check.decide(windows(*[-3] * 8, 5, 5, 5, *[-3] * 8))[0] == "signals_found"


def test_result_that_changes_after_recompression_is_inconclusive():
    assert voice_check.conclude(windows(5, 5), windows(-3, -3))[:2] == ("inconclusive", False)
    assert voice_check.conclude(windows(-3, -3), windows(5, 5))[:2] == ("inconclusive", False)
    assert synthetic_check.conclude(5.0, -1.0) == ("inconclusive", False)
    assert synthetic_check.conclude(5.0, 4.0) == ("signals_found", True)


def test_too_few_face_samples_are_inconclusive():
    assert face_check.decide([0.0, 0.25], np.array([9.0, 9.0]), 0.25)[0] == "inconclusive"


def test_voice_input_does_not_depend_on_sample_rate(tmp_path):
    """R4: the original read features at the file's own rate, so the same sound scored differently."""
    loaded = []
    for rate in (16000, 44100, 48000):
        path = tmp_path / f"{rate}.wav"
        path.write_bytes(wav(2, rate))
        loaded.append(media.load_audio(path)[0])
    size = min(map(len, loaded)) - 800
    assert max(map(len, loaded)) - min(map(len, loaded)) < 100
    assert max(np.abs(loaded[0][400:size] - other[400:size]).max() for other in loaded[1:]) < 0.02


def _clip(path, colours):
    import av
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 160, 120, "yuv420p"
        for value in colours:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.full((120, 160, 3), value, np.uint8), format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_videos_do_not_leak_into_each_other_and_stay_in_order(tmp_path, monkeypatch):
    """R1, R2, R6: the original mixed faces from earlier videos, deleted its input and read frames out of order."""
    from aletheia.checks.base import Context
    from aletheia.detectors.face import Face
    first, second = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _clip(first, [200] * 30)
    _clip(second, np.linspace(10, 120, 30).astype(int))
    before = second.read_bytes()

    def locate(image):
        return [Face((20, 20, 100, 100), np.zeros((5, 2)), 0.9, np.full((224, 224, 3), image.mean(), np.uint8))]
    monkeypatch.setattr(face_check.face, "locate", locate)
    monkeypatch.setattr(face_check.face, "score", lambda crops, batch_size=32: np.array([float(c.mean()) for c in crops]))
    monkeypatch.setattr(face_check.face, "influence_map", lambda crop, grid=7: np.zeros((224, 224), np.float32))

    def run(path):
        return face_check.run(Context(path, "video", path.name, "0" * 64, path.stat().st_size, "original", lambda *a: "art_x", lambda v: None))
    alone = run(second).data["people"][0]["timeline"]
    run(first)
    after = run(second).data["people"][0]["timeline"]
    assert alone == after
    assert [s["frame"] for s in after] == sorted(s["frame"] for s in after)
    assert after[0]["score"] < after[-1]["score"] < 150
    assert second.read_bytes() == before


def test_picture_without_a_face_is_not_a_failure(tmp_path, monkeypatch):
    """R11: the original stopped with an error when there was no face."""
    from aletheia.checks.base import Context

    from .conftest import png
    path = tmp_path / "wall.png"
    path.write_bytes(png())
    monkeypatch.setattr(face_check.face, "locate", lambda image: [])
    result = face_check.run(Context(path, "image", "wall.png", "0" * 64, 1, "original", lambda *a: "", lambda v: None))
    assert result.status == "not_applicable"


def test_screenshots_and_documents_are_not_judged_as_photographs(tmp_path):
    from PIL import Image, ImageDraw

    from aletheia.checks.base import Context
    page = Image.new("RGB", (900, 1400), "white")
    draw = ImageDraw.Draw(page)
    for y in range(80, 1300, 60):
        draw.text((60, y), "Amount AED 45,000.00 transferred", fill="black")
    page.save(tmp_path / "receipt.png")
    result = synthetic_check.run(Context(tmp_path / "receipt.png", "image", "receipt.png", "0" * 64, 1, "original", lambda *a: "", lambda v: None))
    assert result.status == "not_applicable"
    noise = np.random.default_rng(0).integers(0, 255, (600, 600, 3), np.uint8)
    assert not synthetic_check.is_graphic(Image.fromarray(noise))


def _tracked(monkeypatch, *tracks):
    """A video whose tracked faces are given as (seconds on screen, face width, score)."""
    from aletheia.checks import face as check
    items = [[{"frame": i, "time_s": i / 4, "box": [0, 0, width, width], "score": score, "crop": np.zeros((224, 224, 3), np.uint8)} for i in range(int(seconds * 4))] for seconds, width, score in tracks]
    monkeypatch.setattr(check, "probe", lambda path: {"duration_s": 20.0})
    monkeypatch.setattr(check, "_sample", lambda *a, **k: {"rate": 4.0, "frames": 80, "samples": 80, "size": [1920, 1080], "tracks": [SimpleNamespace(items=i) for i in items]})
    monkeypatch.setattr(check, "_recheck", lambda kept: kept[0]["score"])
    monkeypatch.setattr(check.face, "influence_map", lambda crop: np.zeros((224, 224), np.float32))
    return check._video(SimpleNamespace(path="clip.mp4", kind="video", progress=lambda share: None, save_image=lambda *a: "art_1"))


def test_a_small_or_brief_face_cannot_raise_a_signal(monkeypatch):
    result = _tracked(monkeypatch, (1.25, 200, 9.0), (10, 60, 9.0), (10, 200, -3.0))
    assert result.interpretation == "no_signals_found"
    assert [p["result"] for p in result.data["people"]] == ["not_examined", "not_examined", "no_signals_found"]
    assert "face 1, 2" in result.warnings[0]


def test_a_clear_face_still_raises_a_signal(monkeypatch):
    result = _tracked(monkeypatch, (1.25, 200, -3.0), (10, 200, 9.0))
    assert result.interpretation == "signals_found" and result.summary.startswith("Face 2 ")


def test_a_video_without_a_clear_face_does_not_apply(monkeypatch):
    result = _tracked(monkeypatch, (10, 60, 9.0))
    assert result.status == "not_applicable" and result.interpretation is None


def test_measurements_judge_every_clear_face_like_the_product():
    from scripts.calibrate import clear_faces
    track = lambda n, width: {"times": [i / 4 for i in range(n)], "values": [1.0] * n, "sides": [width] * n, "recompressed": [0.5] * n, "step": 0.25}
    assert len(clear_faces([track(40, 200), track(40, 200), track(4, 200), track(40, 50)])) == 2
    assert clear_faces([track(4, 200)]) is None


@pytest.mark.parametrize(("again", "expected"), [(3.0, "signals_found"), (1.0, "signals_found"), (-1.0, "inconclusive")])
def test_a_face_signal_must_not_vanish_after_recompression(again, expected):
    assert face_check.conclude([i / 4 for i in range(40)], np.full(40, 5.0), 0.25, again)[0] == expected
