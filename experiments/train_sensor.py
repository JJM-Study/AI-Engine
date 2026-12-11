"""Compare a CPU MLP, KNN and a load threshold on held-out simulated sessions."""
import argparse
import csv
import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from engine.sensor_model import FEATURES, LABELS, SensorNet


def simulate(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for session in range(40):
        target = session % 2
        # Labels come from the simulated operating scenario before measurement noise.
        load = rng.uniform(70, 91) if target else rng.uniform(36, 58)
        offset = rng.normal(0, 2)
        temperature = 32.0 + offset
        split = "train" if session < 24 else "validation" if session < 32 else "test"
        for step in range(18):
            temperature += (27 + 0.39 * load - temperature) * 0.09
            values = [temperature + rng.normal(0, 1.2), max(0, 0.2 + load * 0.015 + rng.normal(0, 0.10)),
                      np.clip(load + offset + rng.normal(0, 6), 0, 100)]
            rows.append((session, step, split, *values, target))
    return rows


def evaluate(y, prediction):
    return {"accuracy": accuracy_score(y, prediction),
            "macroF1": f1_score(y, prediction, average="macro", labels=[0, 1]),
            "confusionMatrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def run(directory: Path, seed: int):
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rows = simulate(seed)
    with (directory / "sensor-sessions.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("session", "step", "split", *FEATURES, "label"))
        writer.writerows((*row[:-1], LABELS[row[-1]]) for row in rows)
    sets = {}
    for split in ("train", "validation", "test"):
        samples = [row for row in rows if row[2] == split]
        sets[split] = (torch.tensor([row[3:6] for row in samples], dtype=torch.float32),
                       torch.tensor([row[-1] for row in samples], dtype=torch.long))
    x, y = sets["train"]
    vx, vy = sets["validation"]
    tx, ty = sets["test"]
    validation = {}
    candidates = {}
    for hidden in (4, 8):
        torch.manual_seed(seed)
        net = SensorNet(hidden)
        net.mean.copy_(x.mean(0))
        net.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-6))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
        for _ in range(100):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(net(x), y)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation[hidden] = float(torch.nn.functional.cross_entropy(net(vx), vy))
        candidates[hidden] = net
    hidden = min(validation, key=validation.get)
    net = candidates[hidden].eval()
    artifact = {"hidden": hidden, "features": list(FEATURES), "labels": list(LABELS),
                "state_dict": net.state_dict()}
    buffer = BytesIO()
    torch.save(artifact, buffer)
    with NamedTemporaryFile(dir=directory, delete=False) as output:
        output.write(buffer.getvalue())
        pending = Path(output.name)
    pending.replace(directory / "sensor-load-mlp.pt")
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)).fit(x.numpy(), y.numpy())
    with torch.inference_mode():
        prediction = net(tx).argmax(1).numpy()
    report = {"dataset": "simulated-load-v1", "seed": seed, "sessions": {"train": 24, "validation": 8, "test": 8},
              "rowsPerSession": 18, "features": list(FEATURES), "labels": list(LABELS),
              "torch": str(torch.__version__), "numpy": np.__version__, "sklearn": sklearn.__version__,
              "epochs": 100, "learningRate": 0.02, "hidden": hidden, "validationLoss": validation,
              "test": {"mlp": evaluate(ty, prediction), "knn": evaluate(ty, knn.predict(tx.numpy())),
                       "loadRule65": evaluate(ty, (tx[:, 2] >= 65).numpy())}}
    (directory / "sensor-evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.seed), indent=2))
