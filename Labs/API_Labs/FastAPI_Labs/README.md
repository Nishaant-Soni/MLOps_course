# FastAPI Lab – Wine Cultivar Classifier API

This lab serves a machine-learning model as a REST API with [FastAPI](https://fastapi.tiangolo.com/) and [uvicorn](https://www.uvicorn.org/).
It started from the course's FastAPI lab, which served an Iris decision tree. I reworked the **API layer itself** (how the model is loaded, validated, served, secured and observed). I also switched the model to a RandomForest pipeline trained on the UCI **Wine** dataset.

Section 1 lists what I changed. Sections 2–5 explain how to install, run and test the lab.

---

## 1. Changes I made vs. the original lab

The original lab had one `POST /predict` endpoint that loaded `iris_model.pkl` from disk **on every request** and returned only a class number. My changes, grouped by FastAPI concept:

### 1.1 Model lifecycle: lifespan startup loading and hot reload (`main.py`, `predict.py`)
- **Before:** `predict_data()` called `joblib.load("../model/iris_model.pkl")` on every request. That meant repeated disk I/O, and the relative path only worked when you started from `src/`.
- **After:** A FastAPI **`lifespan`** handler builds a `ModelService` and loads the model **once** at startup, storing it on `app.state`. Routes get it through **dependency injection** (`Depends(get_model_service)`).
- If the model file is missing, the app still starts. `/health` returns **503** and prediction calls return a clear 503 message (a custom **exception handler** for `ModelNotLoadedError`) instead of a generic 500.
- `POST /model/reload` swaps in a newly trained model **without restarting the server**. The swap is protected by a lock so requests already in progress always see a consistent model.
- Paths are resolved relative to the code (`config.py`), so the app works from any directory, and they can be overridden with environment variables.

### 1.2 Validation with Pydantic v2 (`schemas.py`)
- Every input field has a **range constraint** (`Field(gt=0, le=20)` and so on). Negative or impossible values get a **422** with one error per field.
- `extra="forbid"` rejects unknown or misspelled fields (for example `"colour"`) instead of silently ignoring them.
- An **example payload** is part of the schema, so the `/docs` page is pre-filled with a working request.
- `BatchRequest` limits batches to between 1 and `MAX_BATCH_SIZE` samples.

### 1.3 Richer responses and new endpoints (`main.py`, `predict.py`)
- `/predict` now returns the **cultivar name**, **confidence**, **probabilities for every class**, the **model version** that produced the prediction, and **warnings** when an input is valid but outside the range the model saw in training. Example: `proline=2400` is allowed, but the largest value in the training split was 1515.
- `/predict/batch` classifies many samples in **one** call to the model.
- `/model/info` exposes the metadata saved at training time, including test accuracy and macro F1.
- Endpoints are grouped by **tags** in the OpenAPI docs, and each one declares a `response_model`.

### 1.4 Security: API-key dependency (`main.py`)
- The admin endpoint `/model/reload` is protected by FastAPI's **`APIKeyHeader`** security scheme. It returns **401** without a valid `X-API-Key`. The key is compared with `secrets.compare_digest` so timing differences don't leak it. It compares bytes rather than strings, so a header with non-ASCII characters gets a 401 instead of crashing the server with a 500. Because it uses a security scheme, the `/docs` page shows an **Authorize** button.

### 1.5 Observability: HTTP middleware (`main.py`)
- A custom **`@app.middleware("http")`** gives every request an `X-Request-ID` (or reuses one the client sends) and adds an `X-Process-Time-Ms` header. It also logs one line per request with method, path, status and latency.

### 1.6 Concurrency fix: sync vs. async handlers (`main.py`)
- The original declared `predict` as `async def` even though model inference is CPU-bound. That blocks the event loop and stalls every other request while it runs.
- The prediction and reload routes are now plain `def`. FastAPI runs those in a **thread pool**, so the server keeps handling other requests in the meantime. Lightweight routes (`/health`, `/model/info`) stay `async`.

### 1.7 Model and data (`data.py`, `train.py`)
- **Dataset:** Iris (4 features) → **UCI Wine** (178 samples, 13 chemical features, 3 cultivars), with a stratified 75/25 split.
- **Model:** `DecisionTreeClassifier` → a **`StandardScaler` + `RandomForestClassifier`** pipeline.
- `train.py` saves a **single bundle** containing the pipeline plus metadata: version, timestamp, sklearn version, feature and class names, test metrics, and the training range of each feature. The API uses this bundle for `/model/info`, version tags and out-of-range warnings.

### 1.8 Automated tests (`tests/test_api.py`)
- 10 `pytest` tests using FastAPI's `TestClient`. They cover the happy path, 422 validation, out-of-range warnings, batch limits, model info, 401/200 API-key behaviour, and 503 when the model is missing.

---

## 2. What you need to install

| Tool | Version | Why |
|---|---|---|
| Python | **3.10 – 3.12** (tested on 3.12.6) | `scikit-learn==1.5.1` has no wheels for Python 3.13+ |
| pip | comes with Python | installs the dependencies |
| git | any recent | clones the repo |
| curl | any (pre-installed on macOS/Linux and Windows 10+) | optional, for calling the API from a terminal |

**Install Python**
- **macOS:** `brew install python@3.12`, or use the installer from <https://www.python.org/downloads/>
- **Windows:** use the installer from <https://www.python.org/downloads/> and tick **"Add python.exe to PATH"**
- **Linux (Debian/Ubuntu):** `sudo apt install python3.12 python3.12-venv`

Check it: `python3 --version` (on Windows: `python --version`) should print 3.10, 3.11 or 3.12.

Python packages (installed in section 3 from `requirements.txt`):

```
scikit-learn==1.5.1     # model training / inference
fastapi[all]==0.111.1   # FastAPI + uvicorn + pydantic v2 + httpx (for TestClient)
pytest==8.3.3           # test runner
```

---

## 3. Setup

```bash
# Clone the repo and move into the lab
git clone https://github.com/Nishaant-Soni/MLOps_course.git
cd MLOps_course/Labs/API_Labs/FastAPI_Labs

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

Your prompt should now start with `(.venv)`. Every command below assumes the venv is active.

### Project structure

```
FastAPI_Labs/
├── model/
│   └── wine_model.pkl      # model bundle (pipeline + metadata), created by train.py
├── src/
│   ├── config.py           # paths and settings, overridable with env vars
│   ├── data.py             # loads and splits the Wine dataset
│   ├── train.py            # trains the pipeline and saves the model bundle
│   ├── predict.py          # ModelService: loads the model once, predicts, hot-reloads
│   ├── schemas.py          # Pydantic request/response models with validation
│   └── main.py             # FastAPI app: lifespan, middleware, routes, auth
├── tests/
│   └── test_api.py         # 10 API tests using FastAPI's TestClient
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 4. Running the lab

### Step 1: Train the model

```bash
cd src
python train.py
```

A successful run prints something like:

```
Saved model bundle to .../FastAPI_Labs/model/wine_model.pkl
  version       : 20261129215230
  test accuracy : 1.0
  test F1 macro : 1.0
```

The Wine dataset ships with scikit-learn, so nothing is downloaded. The version is the training timestamp (UTC), so yours will differ.

### Step 2: Start the API

From inside `src/`:

```bash
uvicorn main:app --reload
```

On a successful start, the log shows the model loading once at startup:

```
INFO:     Waiting for application startup.
... INFO wine_api: Loaded model 20261129215230 from .../model/wine_model.pkl
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

(`main` is the file `main.py`, `app` is the FastAPI object in it, and `--reload` restarts the server when code changes. Use `--reload` only during development.)

### Step 3: Try it in the browser

Open **<http://127.0.0.1:8000/docs>**. You'll see the interactive Swagger UI with endpoints grouped under **health**, **prediction** and **model**. The lock icon on `/model/reload` means it requires the API key.

![Swagger docs page](assets/docs.png)

Click `POST /predict`, then **Try it out**. The request body is pre-filled with a valid example from the schema:

![POST /predict request body](assets/predict_response1.png)

Click **Execute**. A successful call returns **200** with the predicted cultivar, confidence, per-class probabilities, any out-of-range warnings and the model version. The response headers include `x-process-time-ms` and `x-request-id`, which are added by the custom middleware:

![POST /predict response](assets/predict_response2.png)

To call `POST /model/reload` from the docs page, click **Authorize** (top right) and enter the API key `lab-admin-key`.

### Step 4: Try it from a terminal

Open a **second terminal** while the server keeps running:

```bash
# Health check
curl http://127.0.0.1:8000/health
# {"status":"healthy","model_loaded":true,"model_version":"20261129215230"}

# Single prediction (-i also prints the response headers)
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"alcohol":13.2,"malic_acid":1.78,"ash":2.14,"alcalinity_of_ash":11.2,"magnesium":100,
       "total_phenols":2.65,"flavanoids":2.76,"nonflavanoid_phenols":0.26,"proanthocyanins":1.28,
       "color_intensity":4.38,"hue":1.05,"od280_od315_of_diluted_wines":3.4,"proline":1050}'
```

Expected response:

```
HTTP/1.1 200 OK
x-request-id: c4ff6798ffc8
x-process-time-ms: 2.93

{"label":0,"cultivar":"cultivar_1","confidence":0.97,
 "probabilities":{"cultivar_1":0.97,"cultivar_2":0.02,"cultivar_3":0.01},
 "warnings":[],"model_version":"20261129215230"}
```

More calls:

```bash
# Batch prediction (expect cultivar_2 and cultivar_3)
curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" -d '{"samples":[
 {"alcohol":12.37,"malic_acid":0.94,"ash":1.36,"alcalinity_of_ash":10.6,"magnesium":88,"total_phenols":1.98,"flavanoids":0.57,"nonflavanoid_phenols":0.28,"proanthocyanins":0.42,"color_intensity":1.95,"hue":1.05,"od280_od315_of_diluted_wines":1.82,"proline":520},
 {"alcohol":13.17,"malic_acid":2.59,"ash":2.37,"alcalinity_of_ash":20,"magnesium":120,"total_phenols":1.65,"flavanoids":0.68,"nonflavanoid_phenols":0.53,"proanthocyanins":1.46,"color_intensity":9.3,"hue":0.6,"od280_od315_of_diluted_wines":1.62,"proline":840}]}'

# Invalid input: returns 422 with one error per bad or missing field
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"alcohol":-1}'

# Model metadata and test metrics
curl http://127.0.0.1:8000/model/info

# Hot reload: 401 without a key, 200 with one
curl -X POST http://127.0.0.1:8000/model/reload
curl -X POST http://127.0.0.1:8000/model/reload -H "X-API-Key: lab-admin-key"
# {"status":"reloaded","previous_version":"...","current_version":"..."}
```

> **Windows PowerShell:** `curl` is an alias for something else there. Use `curl.exe`, or just use the `/docs` page.

To try hot reload: leave the server running, run `python train.py` again in another terminal, then call `/model/reload` with the key. `current_version` changes to the new timestamp without restarting the server.

Each request is also logged by the server with its ID, status and latency:

```
INFO wine_api: id=c4ff6798ffc8 POST /predict -> 200 (2.93 ms)
INFO wine_api: id=b0880b95fff1 POST /predict -> 422 (0.55 ms)
```

Stop the server with `Ctrl+C`.

### Step 5: Run the tests

From the lab root (`FastAPI_Labs/`, not `src/`):

```bash
cd ..          # if you are still in src/
pytest -v
```

A successful run ends with:

```
tests/test_api.py::test_health_ok PASSED
tests/test_api.py::test_health_503_when_model_missing PASSED
tests/test_api.py::test_predict_single PASSED
tests/test_api.py::test_predict_rejects_negative_value PASSED
tests/test_api.py::test_predict_rejects_missing_and_extra_fields PASSED
tests/test_api.py::test_out_of_range_warning PASSED
tests/test_api.py::test_batch PASSED
tests/test_api.py::test_batch_limits PASSED
tests/test_api.py::test_model_info PASSED
tests/test_api.py::test_reload_requires_api_key PASSED
======================== 10 passed ========================
```

The tests train their own model in a temporary folder, so they don't need Step 1 and don't overwrite `model/wine_model.pkl`. (Two deprecation warnings from starlette/anyio are harmless.)

### Configuration (optional)

| Env var | Default | Meaning |
|---|---|---|
| `API_KEY` | `lab-admin-key` | key required in the `X-API-Key` header for `/model/reload` |
| `MODEL_PATH` | `<lab>/model/wine_model.pkl` | where `train.py` writes the model and the API reads it |
| `MAX_BATCH_SIZE` | `100` | maximum number of samples per `/predict/batch` request |

Example: `API_KEY=my-secret uvicorn main:app`

---

## 5. API reference

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/` | – | service name, version and links |
| GET | `/health` | – | **200** if the model is loaded, **503** if not |
| POST | `/predict` | – | classify one sample: label, cultivar, confidence, per-class probabilities, out-of-range warnings |
| POST | `/predict/batch` | – | classify 1–100 samples in one request |
| GET | `/model/info` | – | model version, training time, algorithm, features, classes, test metrics |
| POST | `/model/reload` | `X-API-Key` | reload the model from disk without restarting |

Request body fields (all required, all numbers): `alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`, `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`, `color_intensity`, `hue`, `od280_od315_of_diluted_wines`, `proline`.
