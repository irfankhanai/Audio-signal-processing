import csv
from collections import Counter
from pathlib import Path

import soundfile as sf


MANIFEST = Path(__file__).resolve().parents[1] / "data" / "recordings.csv"
CLASSES = ("car", "tram")
SPLITS = ("train", "validation", "test")


def read_recordings(manifest=MANIFEST):
    """Check recording identities, WAV files and uploader assignments."""
    recordings = []
    uploaders = {}
    seen_ids = set()
    seen_paths = set()
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = {"freesound_id", "uploader", "license", "class_label", "relative_path", "split"}
        if not fields <= set(reader.fieldnames or []):
            raise ValueError(f"{manifest}: expected columns {sorted(fields)}")
        for row in reader:
            location = f"{manifest.name}, line {reader.line_num}"
            if None in row or not all((value or "").strip() for value in row.values()):
                raise ValueError(f"{location}: fill in all six fields")
            row = {key: value.strip() for key, value in row.items()}
            label, split = row["class_label"], row["split"]
            if label not in CLASSES or split not in SPLITS:
                raise ValueError(f"{location}: expected class {CLASSES} and split {SPLITS}")
            uploader = row["uploader"].casefold()
            if uploaders.setdefault(uploader, split) != split:
                raise ValueError(f"{location}: uploader {uploader} appears in multiple splits")
            relative = Path(row["relative_path"])
            path = (manifest.parent / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(manifest.parent.resolve()):
                raise ValueError(f"{location}: give a path relative to the data folder")
            if row["freesound_id"] in seen_ids or path in seen_paths:
                raise ValueError(f"{location}: repeated Freesound ID or audio file")
            seen_ids.add(row["freesound_id"])
            seen_paths.add(path)
            if not path.is_file():
                raise ValueError(f"{location}: missing {relative}")
            info = sf.info(path)
            if info.format not in {"WAV", "WAVEX", "RF64"} or not 5 <= info.duration <= 6:
                raise ValueError(f"{location}: prepare a 5–6 second WAV for {relative}")
            recordings.append((path, label, split))
    if not recordings:
        raise ValueError("No clips listed yet. Add the first recording to data/recordings.csv.")
    return recordings


if __name__ == "__main__":
    try:
        counts = Counter((split, label) for _, label, split in read_recordings())
    except (ValueError, OSError, sf.LibsndfileError) as error:
        raise SystemExit(str(error))
    print("split       car  tram")
    for split in SPLITS:
        print(f"{split:10} {counts[split, 'car']:4} {counts[split, 'tram']:5}")
