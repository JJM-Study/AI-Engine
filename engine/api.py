import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException

from .sensor_model import SensorModel
from .text_model import TextModel

MODEL_ID = "chatbot-answer-knn"
SENSOR_ID = "sensor-load-mlp"
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "chatbot-answer-knn.pkl"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("AI_ENGINE_MODEL_PATH", DEFAULT_MODEL))
    sensor_path = Path(os.environ.get("AI_ENGINE_SENSOR_PATH", DEFAULT_MODEL.with_name("sensor-load-mlp.pt")))
    app.state.models = {
        MODEL_ID: (TextModel.load(path), TextInput),
        SENSOR_ID: (SensorModel.load(sensor_path), SensorInput),
    }
    yield


app = FastAPI(title="AI Engine", lifespan=lifespan)


class TextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]


    def features(self):
        return self.text


class SensorInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    temperature: float = Field(ge=-273.15, description="Degrees Celsius")
    vibration: float = Field(ge=0, description="Millimetres per second")
    load: float = Field(ge=0, le=100, description="Percent")

    def features(self):
        return [self.temperature, self.vibration, self.load]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: TextInput | SensorInput


class Output(BaseModel):
    label: str


class Prediction(BaseModel):
    modelId: str
    version: str
    output: Output


class Error(BaseModel):
    code: str
    message: str


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content=Error(code=code, message=message).model_dump())


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    return error_response(422, "INVALID_INPUT", "The input must match the selected model schema.")


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    if exc.detail == "MODEL_NOT_FOUND":
        return error_response(404, "MODEL_NOT_FOUND", "Unknown model ID.")
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": "HTTP_ERROR", "message": str(exc.detail)},
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    logger.error("Inference request failed for model %s", request.path_params.get("model_id"), exc_info=exc)
    return error_response(500, "INTERNAL_ERROR", "The engine could not complete this request.")


@app.get("/health")
def health() -> dict[str, Literal["ok"]]:
    return {"status": "ok"}


@app.get("/models")
def models(request: Request):
    return [
        {"modelId": key, "version": model.version, "inputSchema": schema.model_json_schema()}
        for key, (model, schema) in request.app.state.models.items()
    ]


@app.post("/models/{model_id}/predict", response_model=Prediction,
          responses={404: {"model": Error}, 422: {"model": Error}, 500: {"model": Error}})
def predict(model_id: str, payload: PredictionRequest, request: Request) -> Prediction:
    entry = request.app.state.models.get(model_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="MODEL_NOT_FOUND")
    model, schema = entry
    if not isinstance(payload.input, schema):
        return error_response(422, "INVALID_INPUT", "The input must match the selected model schema.")
    label = model.predict(payload.input.features())
    return Prediction(modelId=model_id, version=model.version, output=Output(label=label))
