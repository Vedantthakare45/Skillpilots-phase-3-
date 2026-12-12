# Model Registry

[![CI](https://github.com/YOUR_USERNAME/YOUR_REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/YOUR_REPO/actions/workflows/ci.yml)

A small, dependency-free Python script that stores machine-learning models with **timestamped, versioned filenames** and **JSON metadata**, then loads the latest (or a chosen) version later.

## Features

- Versioned filenames: `<name>_<YYYYMMDD>_v<N>.pkl` (version auto-increments per model name)
- JSON metadata next to each model: model type, parameters, performance metrics, timestamp, SHA-256 checksum, schema version
- Loader that picks the **latest version based on metadata**, or a specific version
- Simple CLI to list versions and load one
- Clear error handling for missing files, corrupt files and incompatible versions
- Python standard library only, no installs needed

## Requirements

- Python 3.8+

## Project structure

```
.
├── model_registry.py   # the registry (library + CLI)
├── train_model.py      # trains a regression model and saves it to the registry
├── app.py              # Flask prediction service
├── monitoring.py       # rotating logger, latency decorator, metrics
├── shap_report.py      # SHAP plots + HTML report
├── titanic_pipeline.py # Titanic Gradient Boosting pipeline with ROC-AUC
├── mnist_train.py      # MNIST feed-forward network (TensorFlow Keras)
├── requirements-mnist.txt    # TensorFlow, h5py
├── requirements-report.txt   # extra packages for the report (shap, matplotlib)
├── requirements.txt
├── Dockerfile
├── pytest.ini
├── tests/              # unit tests
├── .github/workflows/ci.yml   # CI pipeline
├── .dockerignore
├── README.md
└── .gitignore
```

After saving models, a registry folder is created:

```
model_registry/
├── churn_20261205_v1.pkl
├── churn_20261205_v1.json
├── churn_20261206_v2.pkl
└── churn_20261206_v2.json
```

## Usage

### As a library

```python
from model_registry import save_model, load_model

# Save a model (version number is assigned automatically)
meta = save_model(
    model,                          # any picklable object (e.g. a scikit-learn model)
    name="churn",                   # letters, digits, hyphens (no underscores/spaces)
    model_type="LogisticRegression",
    parameters={"C": 1.0, "max_iter": 200},
    metrics={"accuracy": 0.91, "f1": 0.88},
)
print(meta["model_file"])           # churn_20261205_v1.pkl

# Load the latest version
model, meta = load_model("churn")

# Load a specific version
model, meta = load_model("churn", version=1)
```

### From the command line

```bash
# Save a sample model to try things out
python model_registry.py demo

# List all versions (optionally filter by name)
python model_registry.py list
python model_registry.py list --name demo

# Load the latest version, or a chosen one
python model_registry.py load demo
python model_registry.py load demo --version 1

# Use a different registry folder
python model_registry.py --registry my_models list
```

Example `list` output:

```
NAME            VER   CREATED (UTC)              TYPE                  METRICS
demo            v1    2026-12-05T16:09:18+00:00  DemoLinearModel       accuracy=0.9, f1=0.87
demo            v2    2026-12-05T16:09:18+00:00  DemoLinearModel       accuracy=0.9, f1=0.87
```

## Flask prediction service

`app.py` loads a regression model from the registry at startup and serves predictions over HTTP.

```bash
pip install -r requirements.txt
python train_model.py     # saves a Ridge regression model (v1) into model_registry/
python app.py             # serves on http://127.0.0.1:5000
```

Test it with curl:

```bash
# Health / model info
curl http://127.0.0.1:5000/

# Single prediction (diabetes dataset has 10 features)
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[0.038,0.050,0.061,0.022,-0.044,-0.034,-0.043,-0.002,0.019,-0.017]}'
# {"model":"diabetes-regressor","prediction":181.72...,"version":1}

# Batch prediction: send a list of rows
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[[0.038,0.050,0.061,0.022,-0.044,-0.034,-0.043,-0.002,0.019,-0.017],[-0.001,-0.044,-0.051,-0.026,-0.008,-0.019,0.008,-0.039,-0.068,-0.092]]}'
```

In Postman: `POST http://127.0.0.1:5000/predict`, Body -> raw -> JSON, same payload as above.

Invalid input (wrong feature count, non-numeric values, missing `features`, bad JSON) returns HTTP 400 with `{"error": "..."}`.

Configuration via environment variables: `MODEL_NAME`, `MODEL_VERSION` (default: latest), `REGISTRY_DIR`, `PORT`.

## Titanic pipeline (Gradient Boosting + ROC-AUC)

`titanic_pipeline.py` cleans the Titanic data, builds a scikit-learn `Pipeline` with feature selection and a `GradientBoostingClassifier`, and reports the test ROC-AUC. It needs the standard Kaggle `train.csv` (download it from Kaggle; it is not included in this repo).

```bash
python titanic_pipeline.py --data train.csv
python titanic_pipeline.py --data train.csv --k 6 --test-size 0.25
```

1. **Load and clean:** keeps `Survived, Pclass, Sex, Age, SibSp, Parch, Fare, Embarked`; normalises text, turns impossible values (age <= 0 or > 120, negative fare) into missing values, drops duplicates and rows without a valid label, and prints a short summary of what was found.
2. **Encode and fill:** `Sex` and `Embarked` are one-hot encoded (most frequent value fills gaps); numeric gaps are filled with the median.
3. **Split and scale:** stratified 80/20 train/test split; numeric columns go through `StandardScaler`.
4. **Pipeline:** preprocessing -> `SelectKBest(f_classif, k=8)` -> `GradientBoostingClassifier`.
5. **Train and score:** fits on the training rows, predicts survival probabilities on the test rows and prints the ROC-AUC, plus a 5-fold cross-validated AUC on the training data.

Imputing, encoding and scaling are inside the pipeline, so they are learned from the training rows only and nothing from the test set leaks into training. The tests use a synthetic dataset with the same columns, so they run without the real file.

## MNIST neural network (TensorFlow Keras)

`mnist_train.py` trains a simple feed-forward network on the MNIST handwritten digits and saves it as an `.h5` file.

```bash
pip install -r requirements-mnist.txt   # TensorFlow is a large download
python mnist_train.py                   # saves models/mnist_mlp.h5
python mnist_train.py --epochs 10 --hidden 256 --out models/mnist_big.h5
```

1. **Load:** `keras.datasets.mnist.load_data()` (downloaded once to `~/.keras/datasets`, needs internet).
2. **Preprocess:** pixel values are scaled from 0-255 to 0-1 and each 28x28 image is flattened to 784 values.
3. **Model:** `Sequential`: Input(784) -> Dense(128, relu) -> Dropout(0.2) -> Dense(10, softmax).
4. **Train and save:** Adam optimizer, sparse categorical cross-entropy, 5 epochs with 10% of the training data held out for validation. It prints the test accuracy, saves the `.h5` file and reloads it to check the predictions match.

Load the saved model later:

```python
from tensorflow import keras
model = keras.models.load_model("models/mnist_mlp.h5")
```

Note: `.h5` is Keras's legacy format and newer Keras versions print a warning about it; the newer `.keras` format is recommended for new projects. The preprocessing tests run without TensorFlow; the model tests are skipped when it is not installed.

## SHAP explainability report

`shap_report.py` explains the saved model with SHAP and writes PNG plots plus a short HTML report.

```bash
pip install -r requirements-report.txt   # shap + matplotlib
python train_model.py                    # if no model is saved yet
python shap_report.py                    # writes reports/shap/
```

Options: `--top 5` (number of dependence plots), `--out DIR`, `--name NAME`, `--version N`.

Output in `reports/shap/`:
- `summary_bar.png`: mean absolute SHAP value per feature (feature importance)
- `dependence_<feature>.png`: feature value against SHAP value, for the top features
- `report.html`: open in a browser; shows the model info, a ranked table and all plots

How it works: it loads the latest model from the registry, rebuilds the same test split used in training, creates a `shap.Explainer` with the training data as background, computes SHAP values for the test set, and checks that base value + SHAP values equals each model prediction before drawing anything.

If `shap` is not installed, linear models such as the Ridge model here use the exact closed-form linear SHAP values instead (the same numbers `shap.LinearExplainer` gives for independent features). Other model types need `pip install shap`. The report shows which backend was used.

## Monitoring: /health, /metrics and logs

`monitoring.py` provides a rotating file logger, a `@timed` decorator that measures prediction time, and an in-memory `Metrics` store (latest 1000 latencies, moving average over the last 50 by default).

```bash
curl http://localhost:5000/health
# {"status":"ok","avg_latency_ms":2.7,"moving_avg_latency_ms":2.7,"error_count":1,"total_predictions":3,...}

curl http://localhost:5000/metrics               # Prometheus text format
curl "http://localhost:5000/metrics?format=json" # same data as JSON
```

- **Errors:** every `/predict` request that returns 4xx or 5xx (bad input or server error) increments `error_count`.
- **Latency:** only the model prediction call is timed (not JSON parsing or validation).
- **Logs:** every request and prediction time is written to `logs/api.log`, rotated at 1 MB with 3 old files kept (`api.log.1`, `.2`, `.3`).
- **Prometheus scrape config:**

```yaml
scrape_configs:
  - job_name: ml-api
    static_configs:
      - targets: ["localhost:5000"]
```

Settings: `LOG_DIR` (default `logs`), `LOG_LEVEL` (default `INFO`), `METRICS_WINDOW` (default `50`).

Metrics are kept in memory, so they reset when the server restarts and are per process. With several gunicorn workers each worker keeps its own numbers.

In Docker, view logs with `docker logs ml-api`, or `docker exec ml-api tail -f logs/api.log`.

## Testing and CI

Run the unit tests locally:

```bash
pip install -r requirements.txt pytest
python -m pytest -v
```

The tests cover data loading and splitting, training and evaluation, model saving (filename, metadata, version numbering), loading, and the error paths (missing files, incompatible schema, corrupt or tampered files).

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs on every push and pull request to `main`, on Python 3.10, 3.11 and 3.12. It:

1. Installs the dependencies
2. Runs the unit tests
3. Runs `train_model.py` and checks that `.pkl` and `.json` files were created
4. Loads the saved model and makes a test prediction (serialization round trip)
5. Uploads the model files as a build artifact

The workflow fails if any test fails, if no model files are created, or if the saved model cannot be loaded.

**Badge setup:** replace `YOUR_USERNAME/YOUR_REPO` in the badge at the top of this README with your GitHub username and repository name.

## Docker

The image installs the dependencies, copies the app code, and trains the regression model during the build, so it is ready to serve as soon as it starts.

### 1. Build and tag the image

```bash
docker build -t ml-api:latest .
```

### 2. Run the container (expose the Flask port)

```bash
docker run -d --name ml-api -p 5000:5000 ml-api:latest
```

### 3. Test from your machine

```bash
curl http://localhost:5000/

curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[0.038,0.050,0.061,0.022,-0.044,-0.034,-0.043,-0.002,0.019,-0.017]}'
```

### 4. Test from inside the container

The image has no `curl`, so use Python, which is already installed:

```bash
docker exec ml-api python -c "import urllib.request as u; r=u.Request('http://localhost:5000/predict', b'{\"features\":[0.038,0.050,0.061,0.022,-0.044,-0.034,-0.043,-0.002,0.019,-0.017]}', {'Content-Type':'application/json'}); print(u.urlopen(r).read().decode())"
```

Or install curl in the running container and use it:

```bash
docker exec -u root ml-api sh -c "apt-get update && apt-get install -y curl"
docker exec ml-api curl -s http://localhost:5000/
```

### Useful commands

```bash
docker logs ml-api          # view server logs
docker stop ml-api          # stop the container
docker rm ml-api            # remove it
docker run -d -p 8080:5000 ml-api:latest   # use host port 8080 instead
```

Notes:
- The container sets `HOST=0.0.0.0` so the app is reachable through the published port.
- This uses Flask's built-in development server, which is fine for demos. For production, run it behind a WSGI server such as gunicorn.

## Metadata format

Each model has a `.json` file with the same base name:

```json
{
  "schema_version": 1,
  "name": "demo",
  "version": 2,
  "created_at": "2026-12-05T16:09:18+00:00",
  "model_type": "DemoLinearModel",
  "parameters": {"learning_rate": 0.01, "epochs": 20},
  "metrics": {"accuracy": 0.9, "f1": 0.87},
  "model_file": "demo_20261205_v2.pkl",
  "sha256": "...",
  "python_version": "3.12.0"
}
```

## Error handling

| Situation | Exception | CLI behavior |
|---|---|---|
| Registry folder, model name or version not found | `ModelNotFoundError` | Prints `error: ...`, exit code 1 |
| `.pkl` file missing but metadata exists | `ModelNotFoundError` | Prints `error: ...`, exit code 1 |
| Metadata schema newer/older than supported | `IncompatibleVersionError` | Prints `error: ...`, exit code 1 |
| Bad JSON, checksum mismatch, unreadable pickle | `CorruptModelError` | Prints `error: ...`, exit code 1 |
| Invalid model name | `ValueError` | Prints `error: ...`, exit code 2 |

All registry errors inherit from `RegistryError`, so you can catch them together.

## Security note

Models are serialized with `pickle`. **Only load models from sources you trust**, because unpickling untrusted data can execute arbitrary code. The SHA-256 checksum detects accidental corruption, not malicious tampering.

## License

Add a license of your choice (for example MIT) before publishing.
