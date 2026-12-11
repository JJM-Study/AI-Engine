# AI Engine

Chatbot과 Digital Twin에서 HTTP로 호출할 수 있는 Python 추론 서비스입니다. 첫 모델 `chatbot-answer-knn`은 기존 Chatbot의 TF-IDF 벡터화기와 KNN 분류기를 함께 로드합니다. 현재 이 모델의 라벨은 답변 문장입니다.

## 실행

Python 3.12 기준이며 아래는 저장소 루트에서 실행하는 PowerShell 명령입니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn engine.api:app --host 127.0.0.1 --port 8000
```

`GET /health`로 준비 상태를, `GET /models`로 모델 ID·버전·입력 스키마를 확인합니다. 브라우저에서 `http://127.0.0.1:8000/docs`를 열면 요청을 직접 실행할 수 있습니다.

```powershell
$body = @{ input = @{ text = '물이 얼어붙는 온도는 몇 도인가요?' } } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/models/chatbot-answer-knn/predict -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

응답의 `output.label`은 이 질문에서 `물은 섭씨 0도에서 얼어붙습니다.`입니다. `version`은 모델 파일의 SHA-256입니다. 오류 응답에는 `code`와 `message`가 있습니다. 입력 오류는 422, 미등록 모델은 404, 예기치 않은 서버 오류는 500입니다.

## 모델과 검증

기본 파일은 Study 저장소의 `p_ai/p_ai-flask-api/trained_model.pkl`을 복사한 것으로 scikit-learn 1.5.1에서 학습된 12개 학습 사례를 담고 있습니다. 이 기준 모델로 기존 답변 재현 여부를 확인합니다. 예측 정확도를 측정하려면 별도의 평가 데이터가 필요합니다.

자체 데이터로 학습하려면 UTF-8 CSV의 `text,label` 열을 준비합니다. 학습용으로 분리한 데이터만 전달합니다. 아래 명령을 실행한 뒤 서비스를 재시작하면 새 파일을 로드합니다. pickle 파일은 직접 학습했거나 출처를 신뢰하는 로컬 파일만 지정합니다.

```powershell
.\.venv\Scripts\python -m engine.train training.csv artifacts/local.pkl
$env:AI_ENGINE_MODEL_PATH = (Resolve-Path artifacts/local.pkl).Path
```

검증은 별도 터미널에서 `.\.venv\Scripts\python -m unittest discover -s tests`로 실행합니다.

## Digital Twin 센서 모델과 학습 실습

`sensor-load-mlp`는 동일 시각의 온도(°C), 진동(mm/s), 부하(%)로 가상 설비의 부하 시나리오를 분류합니다. 예를 들어 `{"input":{"temperature":55,"vibration":1.55,"load":88}}`을 `POST /models/sensor-load-mlp/predict`에 보내면 `output.label`에 분류 결과가 돌아옵니다. Digital Twin 화면은 시뮬레이션 출처의 마지막 완전한 측정과 시각을 함께 표시합니다. Chatbot과 Digital Twin 백엔드의 엔진 주소는 `AI_ENGINE_BASE_URL`로 지정합니다. 기본값은 `http://127.0.0.1:8000`입니다.

CPU용 PyTorch 모델의 학습 데이터는 Digital Twin 시뮬레이터의 부하·온도·진동 관계를 바탕으로 생성한 합성 사례입니다. 시나리오로 라벨을 정한 뒤 측정 잡음을 더합니다. 총 40개 세션을 24/8/8로 나누고, 훈련 세션에서만 평균과 표준편차를 구합니다. 검증 손실로 은닉층 크기를 선택한 뒤 테스트 세션에서 KNN과 부하 임계값 65%도 함께 평가합니다. 실설비 고장 예측 성능은 평가하지 않았습니다.

```powershell
.\.venv\Scripts\python -m experiments.gradients
.\.venv\Scripts\python -m experiments.train_sensor --output artifacts/experiment --seed 21
```

출력은 세션 단위 CSV, 학습 가중치·정규화 통계·라벨 순서를 포함한 PyTorch 파일, 모델별 정확도·macro F1·혼동행렬이 담긴 JSON입니다. 기본 모델의 실험 결과는 `artifacts/sensor-evaluation.json`에서 확인할 수 있습니다. 재학습 모델은 `AI_ENGINE_SENSOR_PATH`를 해당 `.pt` 파일로 설정한 후 서비스를 재시작하면 로드됩니다.
