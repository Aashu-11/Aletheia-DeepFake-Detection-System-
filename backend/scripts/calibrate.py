"""Measures the detectors on labelled samples and writes aletheia/calibration.json.

Each sample set is a folder with index.csv (file, label, and optionally notes holding JSON with a speaker). Label 1 means fake.
Half of each set, split by speaker or source where known, chooses the weights and decision points. The other half is only used
for the reported numbers, which come from the same decision functions the product runs.

    python scripts/calibrate.py score voice DIR/InTheWild DIR/ArAD
    python scripts/calibrate.py fit voice DIR/InTheWild DIR/ArAD
"""
import argparse
import csv
import datetime
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aletheia import calibration  # noqa: E402
from aletheia.config import get_settings  # noqa: E402

FALSE_ALARM = 0.01
MISSED = 0.05
NAMES = {"InTheWild": "In-the-Wild, English", "ASVspoof2021_DF": "ASVspoof 2021 DF, re-compressed", "ArAD": "ArAD, Arabic", "images": "Photographs and generated images", "video": "Actor videos and face swaps"}


def index(folder: Path) -> list[dict]:
    with (folder / "index.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        notes = json.loads(row.get("notes") or "{}")
        actor = re.match(r"[rf]_(\d{2})", row["file"])
        row["group"] = str(notes.get("speaker") or notes.get("speaker_id") or (actor and actor[1]) or row["file"])
        row["y"] = int(row["label"])
    return rows


def held_out(group: str) -> bool:
    return hashlib.sha256(f"aletheia:{group}".encode()).digest()[0] % 2 == 1


def cache(check: str, folder: Path) -> Path:
    path = get_settings().data_dir / "calibration" / f"{check}_{folder.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def score_voice(folder: Path, rows: list[dict]) -> list:
    from aletheia.detectors import voice
    from aletheia.media import load_audio, opus_round_trip
    with ThreadPoolExecutor(8) as pool:
        clean = list(pool.map(lambda r: load_audio(folder / r["file"])[0], rows))
        pairs = [clean, list(pool.map(opus_round_trip, clean))]
    columns = []
    for clips in pairs:
        parts = [voice.windows(c) for c in clips]
        a, b = voice.score_batch(np.stack([w for p in parts for *_, w in p]), 32)
        at, column = 0, []
        for part in parts:
            column.append([[s / 16000, e / 16000, float(x), float(y)] for (s, e, _), x, y in zip(part, a[at:], b[at:])])
            at += len(part)
        columns.append(column)
    return [list(pair) for pair in zip(*columns, strict=True)]


def score_synthetic(folder: Path, rows: list[dict]) -> list:
    from PIL import Image

    from aletheia.checks.synthetic import _shared, is_graphic
    from aletheia.detectors import synthetic

    def load(row):
        with Image.open(folder / row["file"]) as image:
            image = image.convert("RGB")
        return image, _shared(image), is_graphic(image)

    out = []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(rows), 60):
            pairs = list(pool.map(load, rows[start:start + 60]))
            scores = zip(synthetic.score([p[0] for p in pairs]).tolist(), synthetic.score([p[1] for p in pairs]).tolist(), pairs, strict=True)
            out += [None if graphic else [a, b] for a, b, (_, _, graphic) in scores]
    return out


def score_face(folder: Path, rows: list[dict]) -> list:
    from aletheia.checks import face as check
    store = cache("faces", folder).with_suffix("")
    store.mkdir(exist_ok=True)
    out = []
    for row in rows:
        path = store / f"{row['file']}.json"
        if not path.exists():
            path.write_text(json.dumps(check.measure(folder / row["file"])))
        out.append(json.loads(path.read_text()))
    return out


def voice_windows(sample):
    from aletheia.detectors.voice import WindowScore
    return [[WindowScore(*w) for w in part] for part in sample]


def voice_level(sample, weights) -> float:
    return float(np.median([weights["spectral"] * w[2] + weights["codec"] * w[3] for w in sample[0]]))


def clear_faces(tracks: list[dict]) -> list[dict] | None:
    """The faces the product would judge in one clip, or None when it would judge none."""
    from aletheia.checks.face import rechecked, usable
    out = []
    for t in tracks:
        kept = usable(t["times"], t["sides"], t["step"])
        if kept:
            again = float(np.mean([t["recompressed"][kept[i]] for i in rechecked(len(kept))]))
            out.append({"times": [t["times"][i] for i in kept], "values": [t["values"][i] for i in kept], "step": t["step"], "again": again})
    return out or None


def install(entry: dict, check: str) -> None:
    calibration._all.cache_clear()
    calibration._all()[check] = entry


def choose(sets: list[tuple[str, np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """The strictest point any one set asks for, so a set with unusual genuine material still controls the result."""
    signal = max(float(np.quantile(v[y == 0], 1 - FALSE_ALARM)) for _, y, v in sets)
    clear = min(float(np.quantile(v[y == 1], MISSED)) for _, y, v in sets)
    return round(signal, 3), round(min(clear, signal - 0.01), 3)


def fit(check: str, folders: list[Path]) -> dict:
    data = [(NAMES.get(f.name, f.name), index(f), json.loads(cache(check, f).read_text())) for f in folders]
    entry: dict = {}
    if check == "voice":
        x, y, w = [], [], []
        for _, rows, samples in data:
            part = [(np.median([[a[2], a[3]] for a in s[0]], 0), r["y"]) for r, s in zip(rows, samples, strict=True) if not held_out(r["group"])]
            labels = np.array([p[1] for p in part])
            x += [p[0] for p in part]
            y += labels.tolist()
            w += [0.5 / max((labels == v).sum(), 1) for v in labels]
        model = LogisticRegression(max_iter=1000).fit(np.array(x), y, sample_weight=np.array(w) * 1000)
        weights = model.coef_[0] / np.abs(model.coef_[0]).sum()
        entry["weights"] = {"spectral": round(float(weights[0]), 4), "codec": round(float(weights[1]), 4)}
        level = lambda s: voice_level(s, entry["weights"])
    elif check == "synthetic":
        level = lambda s: s[0]
    else:
        data = [(n, rows, [clear_faces(s) for s in samples]) for n, rows, samples in data]
        level = lambda s: max(float(np.mean(t["values"])) for t in s)
    usable = [(n, [(r, s) for r, s in zip(rows, samples, strict=True) if s is not None]) for n, rows, samples in data]
    split = {part: [(n, np.array([r["y"] for r, _ in pairs if held_out(r["group"]) is part]), np.array([level(s) for r, s in pairs if held_out(r["group"]) is part])) for n, pairs in usable] for part in (False, True)}
    entry["signal_at"], entry["clear_at"] = choose(split[False])
    install(entry, check)

    def decide(sample) -> str:
        if check == "voice":
            from aletheia.checks.voice import conclude
            return conclude(*voice_windows(sample))[0]
        if check == "synthetic":
            from aletheia.checks.synthetic import conclude
            return conclude(*sample)[0]
        return sample_face(sample)

    def sample_face(sample) -> str:
        from aletheia.checks.face import _combine, conclude
        return _combine([conclude(t["times"], np.array(t["values"]), t["step"], t["again"])[0] for t in sample])

    entry["held_out"] = []
    skipped = {n: sum(s is None and held_out(r["group"]) for r, s in zip(rows, samples, strict=True)) for n, rows, samples in data}
    for (name, pairs), (_, y, values) in zip(usable, split[True], strict=True):
        results = np.array([decide(s) for r, s in pairs if held_out(r["group"])])
        entry["held_out"].append({
            "set": name, "genuine": int((y == 0).sum()), "fake": int(y.sum()), "caught": int(((results == "signals_found") & (y == 1)).sum()),
            "missed": int(((results == "no_signals_found") & (y == 1)).sum()), "false_alarms": int(((results == "signals_found") & (y == 0)).sum()),
            "undecided": int((results == "inconclusive").sum()), "not_examined": skipped[name], "auc": round(float(roc_auc_score(y, values)), 4)})
    names = ", ".join(f"{n} ({sum(not held_out(r['group']) for r, _ in p)})" for n, p in usable)
    entry["basis"] = (f"Decision points chosen on {names} labelled samples: at most {FALSE_ALARM:.0%} of genuine samples in any set above the upper point, "
                      f"at most {MISSED:.0%} of fakes in any set below the lower one. Scores between the two points are inconclusive. "
                      + ("A face swap joins two people. Samples were split by the first person named in the file, so the second may appear in both halves." if check == "face" else
                         "Sets with no speaker or source names were split by file, so the same person may appear in both halves."))
    entry["date"] = datetime.date.today().isoformat()
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["score", "fit"])
    parser.add_argument("check", choices=["voice", "synthetic", "face"])
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    if args.step == "score":
        for folder in args.folders:
            cache(args.check, folder).write_text(json.dumps(globals()[f"score_{args.check}"](folder, index(folder))))
            print("scored", folder.name)
        return
    entry = fit(args.check, args.folders)
    current = json.loads(calibration.PATH.read_text("utf-8")) if calibration.PATH.is_file() else {}
    calibration.PATH.write_text(json.dumps(current | {args.check: entry}, indent=2) + "\n", "utf-8")
    print(json.dumps(entry, indent=1))


if __name__ == "__main__":
    main()
