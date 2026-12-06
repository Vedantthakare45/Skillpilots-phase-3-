# Model Registry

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
├── requirements.txt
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
