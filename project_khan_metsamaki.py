import argparse
import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.feature_extraction import features_for_file
from src.recordings import CLASSES, MANIFEST, SPLITS, read_recordings


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FEATURES = {
    "RMS": slice(26, 28),
    "ZCR": slice(28, 30),
    "Spectral centroid": slice(30, 32),
    "MFCC": slice(0, 26),
    "All four": slice(None),
}
FEATURE_NAMES = (
    [f"MFCC {i} mean" for i in range(13)] + [f"MFCC {i} std" for i in range(13)]
    + ["RMS mean", "RMS std", "ZCR mean", "ZCR std", "Centroid mean", "Centroid std"]
)


def download_recordings():
    """Restore local WAVs from the public previews listed in the manifest."""
    with MANIFEST.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            path = MANIFEST.parent / row["relative_path"]
            if path.exists():
                continue
            with urlopen(row["preview_url"], timeout=30) as response:
                audio, rate = sf.read(io.BytesIO(response.read()))
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, rate)
            print(f"Restored {path.name}")


def plot_training_features(features, labels):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, column, label in zip(
        axes.flat, [26, 28, 30], ["RMS (relative to peak)", "Zero crossings (fraction)", "Spectral centroid (Hz)"]
    ):
        ax.boxplot([features[labels == i, column] for i in range(2)], tick_labels=CLASSES)
        ax.set_ylabel(label)
        ax.set_title("Clip-level means")
    ax = axes[1, 1]
    for i, label in enumerate(CLASSES):
        mfcc = features[labels == i, :13]
        mean, std = mfcc.mean(axis=0), mfcc.std(axis=0)
        ax.plot(range(13), mean, label=label)
        ax.fill_between(range(13), mean - std, mean + std, alpha=0.15)
    ax.set_xlabel("MFCC coefficient index")
    ax.set_ylabel("Coefficient value")
    ax.set_title("Mean clip profiles ± one standard deviation")
    ax.legend()
    fig.savefig(RESULTS / "training_features.png", dpi=180)
    plt.close(fig)


def evaluate():
    data = read_recordings()
    split_data = {}
    counts = {}
    for split in SPLITS:
        clips = [(path, label) for path, label, assigned in data if assigned == split]
        labels = np.array([CLASSES.index(label) for _, label in clips])
        if set(labels) != {0, 1}:
            raise ValueError(f"{split} needs both classes")
        split_data[split] = np.array([features_for_file(path) for path, _ in clips]), labels
        counts[split] = {label: int(np.sum(labels == i)) for i, label in enumerate(CLASSES)}

    train, train_labels = split_data["train"]
    validation, validation_labels = split_data["validation"]
    test, test_labels = split_data["test"]
    scores = {}
    fitted = {}
    for name, columns in FEATURES.items():
        scaler = StandardScaler().fit(train[:, columns])
        model = LogisticRegression(max_iter=1000).fit(scaler.transform(train[:, columns]), train_labels)
        prediction = model.predict(scaler.transform(validation[:, columns]))
        scores[name] = balanced_accuracy_score(validation_labels, prediction)
        fitted[name] = model, scaler

    selected = max(scores, key=scores.get)
    columns = FEATURES[selected]
    model, scaler = fitted[selected]
    predictions = model.predict(scaler.transform(test[:, columns]))
    metrics = {
        "counts": counts,
        "test_errors": [
            {"file": path.name, "actual": label, "predicted": CLASSES[prediction]}
            for (path, label, _), prediction in zip(
                (clip for clip in data if clip[2] == "test"), predictions
            )
            if label != CLASSES[prediction]
        ],
        "validation_balanced_accuracy": scores,
        "selected": selected,
        "test": classification_report(test_labels, predictions, target_names=CLASSES, output_dict=True, zero_division=0),
        "test_confusion_matrix_car_then_tram": confusion_matrix(test_labels, predictions, labels=[0, 1]).tolist(),
    }
    artifact = {
        "feature_set": selected,
        "features": FEATURE_NAMES[columns],
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }
    RESULTS.mkdir(exist_ok=True)
    for name, result in [("metrics.json", metrics), ("model.json", artifact)]:
        (RESULTS / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_training_features(train, train_labels)
    print(json.dumps(metrics, indent=2))


def predict(path):
    model = json.loads((RESULTS / "model.json").read_text(encoding="utf-8"))
    columns = FEATURES[model["feature_set"]]
    scaled = (features_for_file(path)[columns] - np.array(model["mean"])) / model["scale"]
    contributions = scaled * model["weights"]
    score = contributions.sum() + model["intercept"]
    print(f"Prediction: {CLASSES[int(score > 0)]} (tram log-odds {score:+.3f})")
    print(f"Intercept: {model['intercept']:+.3f}")
    for name, contribution in zip(model["features"], contributions):
        print(f"{name}: {contribution:+.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Car versus tram classification")
    parser.add_argument("signal", type=Path, nargs="?", help="classify one WAV using the saved model")
    parser.add_argument("--download", action="store_true", help="restore the course dataset first")
    args = parser.parse_args()
    if args.signal and args.download:
        parser.error("Choose either a signal or --download")
    if args.signal:
        predict(args.signal)
    else:
        if args.download:
            download_recordings()
        evaluate()
