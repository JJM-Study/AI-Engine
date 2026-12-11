from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch
from torch import nn

FEATURES = ("temperature", "vibration", "load")
LABELS = ("NORMAL_LOAD", "HIGH_LOAD")


class SensorNet(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.layers = nn.Sequential(nn.Linear(len(FEATURES), hidden), nn.Tanh(), nn.Linear(hidden, len(LABELS)))

    def forward(self, values):
        return self.layers((values - self.mean) / self.scale)


class SensorModel:
    def __init__(self, net: SensorNet, version: str):
        self.net = net.eval()
        self.version = version

    @classmethod
    def load(cls, path: Path):
        data = path.read_bytes()
        artifact = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
        if tuple(artifact["features"]) != FEATURES or tuple(artifact["labels"]) != LABELS:
            raise ValueError("Unexpected sensor feature order or label mapping")
        net = SensorNet(artifact["hidden"])
        net.load_state_dict(artifact["state_dict"])
        return cls(net, sha256(data).hexdigest())

    @torch.inference_mode()
    def predict(self, values: list[float]) -> str:
        logits = self.net(torch.tensor([values], dtype=torch.float32))
        return LABELS[logits.argmax(dim=1).item()]
