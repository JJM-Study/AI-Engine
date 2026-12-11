import json
import os
import socket
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

import uvicorn

from engine.api import DEFAULT_MODEL, app
from engine.text_model import TextModel
from engine.train import train


class EngineHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings = patch.dict(os.environ, {"AI_ENGINE_MODEL_PATH": str(DEFAULT_MODEL)})
        settings.start()
        cls.addClassCleanup(settings.stop)
        listener = socket.socket()
        cls.addClassCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        cls.base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()

        def stop_server():
            server.should_exit = True
            worker.join(timeout=5)

        cls.addClassCleanup(stop_server)
        deadline = time.monotonic() + 10
        while not server.started:
            if not worker.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Engine failed to start")
            time.sleep(0.02)

    def call(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.base_url + path, data=data, headers={"Content-Type": "application/json"})
        client = build_opener(ProxyHandler({}))
        try:
            response = client.open(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.load(response)

    def test_legacy_predictions_over_http(self):
        cases = {
            "태양계에서 가장 큰 행성은 무엇인가요?": "태양계에서 가장 큰 행성은 목성입니다.",
            "물이 얼어붙는 온도는 몇 도인가요?": "물은 섭씨 0도에서 얼어붙습니다.",
            "클라우드 컴퓨팅이란 무엇인가요?": "클라우드 컴퓨팅은 인터넷을 통해 데이터와 애플리케이션을 저장하고 접근하는 기술입니다.",
            "HTTP와 HTTPS의 차이는 무엇인가요?": "HTTP는 보안되지 않은 프로토콜이고, HTTPS는 SSL/TLS를 사용하여 데이터를 암호화합니다.",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                status, result = self.call("/models/chatbot-answer-knn/predict", {"input": {"text": text}})
                self.assertEqual(status, 200)
                self.assertEqual(result["modelId"], "chatbot-answer-knn")
                self.assertEqual(result["version"], "3d27d9bb71b6e36cdd3ff8af57ef34ba3be7fc1f2b742b00978ebc7e3708a123")
                self.assertEqual(result["output"]["label"], expected)

    def test_health_and_contract(self):
        self.assertEqual(self.call("/health"), (200, {"status": "ok"}))
        status, models = self.call("/models")
        self.assertEqual(status, 200)
        self.assertEqual(models[0]["modelId"], "chatbot-answer-knn")
        self.assertIn("text", models[0]["inputSchema"]["required"])

    def test_invalid_input(self):
        for payload in [{}, {"input": {"text": "   "}}, {"input": {"text": 3}}]:
            with self.subTest(payload=payload):
                status, result = self.call("/models/chatbot-answer-knn/predict", payload)
                self.assertEqual((status, result["code"]), (422, "INVALID_INPUT"))

    def test_sensor_predictions_and_schema(self):
        for load, temperature, vibration, label in [
            (45, 35, 0.85, "NORMAL_LOAD"), (88, 56, 1.6, "HIGH_LOAD")
        ]:
            body = {"input": {"load": load, "temperature": temperature, "vibration": vibration}}
            status, result = self.call("/models/sensor-load-mlp/predict", body)
            self.assertEqual((status, result["output"]["label"]), (200, label))
        for body in [{"text": "hello"}, {"load": 105, "temperature": 35, "vibration": 1}]:
            status, result = self.call("/models/sensor-load-mlp/predict", {"input": body})
            self.assertEqual((status, result["code"]), (422, "INVALID_INPUT"))

    def test_unknown_model(self):
        status, result = self.call("/models/unknown/predict", {"input": {"text": "hello"}})
        self.assertEqual((status, result["code"]), (404, "MODEL_NOT_FOUND"))


class TrainingTests(unittest.TestCase):
    def test_train_save_load(self):
        with TemporaryDirectory() as folder:
            csv_path = Path(folder) / "train.csv"
            model_path = Path(folder) / "model.pkl"
            csv_path.write_text("text,label\nred apple,fruit\nblue sky,weather\n", encoding="utf-8")
            train(csv_path, model_path)
            self.assertEqual(TextModel.load(model_path).predict("red apple"), "fruit")
