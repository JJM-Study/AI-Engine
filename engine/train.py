"""Offline training from a UTF-8 CSV with text and label columns."""
import argparse
import csv
import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier


def train(dataset: Path, destination: Path) -> None:
    with dataset.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or any(not (row.get(key) or "").strip() for row in rows for key in ("text", "label")):
        raise ValueError("CSV requires non-empty text and label values on every row")
    vectorizer = TfidfVectorizer()
    features = vectorizer.fit_transform([row["text"] for row in rows])
    classifier = KNeighborsClassifier(n_neighbors=1).fit(features, [row["label"] for row in rows])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temp = Path(output.name)
    try:
        temp.write_bytes(pickle.dumps((vectorizer, classifier)))
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    train(args.dataset, args.destination)
