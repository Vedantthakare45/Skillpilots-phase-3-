#!/usr/bin/env python3
"""Versioned model registry.

Stores models as timestamped, versioned files with JSON metadata sidecars:

    model_registry/
        churn_20261205_v1.pkl
        churn_20261205_v1.json
        churn_20261206_v2.pkl
        churn_20261206_v2.json

Usage (CLI):
    python model_registry.py demo                      # save a sample model
    python model_registry.py list [--name NAME]        # list versions
    python model_registry.py load NAME [--version N]   # load (latest by default)

Usage (library):
    from model_registry import save_model, load_model
    save_model(model, "churn", "LogisticRegression",
               parameters={"C": 1.0}, metrics={"accuracy": 0.91})
    model, meta = load_model("churn")          # latest version
    model, meta = load_model("churn", 1)       # specific version

SECURITY NOTE: models are serialised with pickle. Only load registries
you trust, since unpickling untrusted data can execute arbitrary code.
"""

import argparse
import hashlib
import json
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REGISTRY = "model_registry"

# Bump SCHEMA_VERSION when the metadata layout changes incompatibly.
SCHEMA_VERSION = 1
MIN_SUPPORTED_SCHEMA = 1

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-]*$")  # no underscores: "_" is the separator


# --------------------------------------------------------------------------
# Errors (Step 5)
# --------------------------------------------------------------------------
class RegistryError(Exception):
    """Base class for registry errors."""


class ModelNotFoundError(RegistryError):
    """No matching model, metadata, or model file was found."""


class IncompatibleVersionError(RegistryError):
    """Metadata schema is newer/older than this script supports."""


class CorruptModelError(RegistryError):
    """Model file is unreadable or fails its checksum."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_metadata(meta_path: Path) -> dict:
    try:
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    except json.JSONDecodeError as e:
        raise CorruptModelError(f"Metadata file is not valid JSON: {meta_path} ({e})")
    except OSError as e:
        raise ModelNotFoundError(f"Cannot read metadata file {meta_path}: {e}")
    if not isinstance(meta, dict) or "version" not in meta or "name" not in meta:
        raise CorruptModelError(f"Metadata file is missing required fields: {meta_path}")
    return meta


def _check_schema(meta: dict) -> None:
    schema = meta.get("schema_version")
    if not isinstance(schema, int):
        raise IncompatibleVersionError(
            f"{meta.get('name')} v{meta.get('version')} has no schema_version in its metadata."
        )
    if schema > SCHEMA_VERSION:
        raise IncompatibleVersionError(
            f"{meta['name']} v{meta['version']} uses metadata schema {schema}, "
            f"but this script supports up to {SCHEMA_VERSION}. Upgrade model_registry.py."
        )
    if schema < MIN_SUPPORTED_SCHEMA:
        raise IncompatibleVersionError(
            f"{meta['name']} v{meta['version']} uses legacy metadata schema {schema}; "
            f"minimum supported is {MIN_SUPPORTED_SCHEMA}."
        )


def _scan(registry_dir: Path, name: str = None) -> list:
    """Return metadata dicts (with '_meta_path') for all readable entries, sorted oldest->newest."""
    if not registry_dir.is_dir():
        return []
    entries = []
    for meta_path in registry_dir.glob("*.json"):
        if name and not meta_path.name.startswith(f"{name}_"):
            continue
        try:
            meta = _read_metadata(meta_path)
        except RegistryError as e:
            print(f"warning: skipping {meta_path.name}: {e}", file=sys.stderr)
            continue
        if name and meta["name"] != name:
            continue
        meta["_meta_path"] = meta_path
        entries.append(meta)
    entries.sort(key=lambda m: (m["name"], m["version"]))
    return entries


# --------------------------------------------------------------------------
# Step 1 + 2: save a model with date/version filename and JSON metadata
# --------------------------------------------------------------------------
def save_model(model, name: str, model_type: str, parameters: dict = None,
               metrics: dict = None, registry_dir: str = DEFAULT_REGISTRY) -> dict:
    """Save `model` as <name>_<YYYYMMDD>_v<N>.pkl plus a matching .json metadata file.

    The version number auto-increments per model name. Returns the metadata dict.
    """
    if not _NAME_RE.match(name or ""):
        raise ValueError("Model name must be alphanumeric (hyphens allowed, no underscores or spaces).")

    reg = Path(registry_dir)
    reg.mkdir(parents=True, exist_ok=True)

    existing = _scan(reg, name)
    version = max((m["version"] for m in existing), default=0) + 1

    now = datetime.now(timezone.utc)
    stem = f"{name}_{now:%Y%m%d}_v{version}"
    model_path = reg / f"{stem}.pkl"
    meta_path = reg / f"{stem}.json"

    try:
        with model_path.open("wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    except (OSError, pickle.PicklingError, TypeError, AttributeError) as e:
        model_path.unlink(missing_ok=True)
        raise RegistryError(f"Failed to serialise model: {e}")

    meta = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "version": version,
        "created_at": now.isoformat(timespec="seconds"),
        "model_type": model_type,
        "parameters": parameters or {},
        "metrics": metrics or {},
        "model_file": model_path.name,
        "sha256": _sha256(model_path),
        "python_version": sys.version.split()[0],
    }
    try:
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
    except (OSError, TypeError) as e:
        model_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        raise RegistryError(f"Failed to write metadata: {e}")

    return meta


# --------------------------------------------------------------------------
# Step 3: loader that selects the latest version from metadata
# --------------------------------------------------------------------------
def load_model(name: str, version: int = None, registry_dir: str = DEFAULT_REGISTRY):
    """Load a model. Without `version`, picks the highest version found in metadata.

    Returns (model, metadata).
    """
    reg = Path(registry_dir)
    if not reg.is_dir():
        raise ModelNotFoundError(f"Registry directory not found: {reg}")

    entries = _scan(reg, name)
    if not entries:
        raise ModelNotFoundError(f"No versions found for model '{name}' in {reg}")

    if version is None:
        meta = entries[-1]  # sorted by version, so last is latest
    else:
        matches = [m for m in entries if m["version"] == version]
        if not matches:
            available = ", ".join(f"v{m['version']}" for m in entries)
            raise ModelNotFoundError(f"'{name}' has no version {version}. Available: {available}")
        meta = matches[0]

    _check_schema(meta)

    model_path = reg / meta.get("model_file", "")
    if not model_path.is_file():
        raise ModelNotFoundError(f"Model file missing for {name} v{meta['version']}: {model_path}")

    expected = meta.get("sha256")
    if expected and _sha256(model_path) != expected:
        raise CorruptModelError(f"Checksum mismatch for {model_path.name}; file may be corrupted.")

    try:
        with model_path.open("rb") as f:
            model = pickle.load(f)
    except Exception as e:  # pickle can raise many exception types
        raise CorruptModelError(f"Could not unpickle {model_path.name}: {e}")

    meta = {k: v for k, v in meta.items() if k != "_meta_path"}
    return model, meta


# --------------------------------------------------------------------------
# Step 4: simple CLI
# --------------------------------------------------------------------------
def _cmd_list(args) -> int:
    entries = _scan(Path(args.registry), args.name)
    if not entries:
        print("No models found.")
        return 0
    print(f"{'NAME':<16}{'VER':<6}{'CREATED (UTC)':<27}{'TYPE':<22}METRICS")
    for m in entries:
        metrics = ", ".join(f"{k}={v}" for k, v in m.get("metrics", {}).items()) or "-"
        print(f"{m['name']:<16}v{m['version']:<5}{m['created_at']:<27}{m.get('model_type', '?'):<22}{metrics}")
    return 0


def _cmd_load(args) -> int:
    model, meta = load_model(args.name, args.version, args.registry)
    print(f"Loaded {meta['name']} v{meta['version']} ({meta['model_type']})")
    print(json.dumps(meta, indent=2))
    print(f"Model object: {model!r}")
    return 0


def _cmd_demo(args) -> int:
    model = {"weights": [0.4, -1.2, 0.7], "bias": 0.1}  # plain dict so it unpickles anywhere
    meta = save_model(
        model, args.name, "DemoLinearModel",
        parameters={"learning_rate": 0.01, "epochs": 20},
        metrics={"accuracy": 0.9, "f1": 0.87},
        registry_dir=args.registry,
    )
    print(f"Saved {meta['model_file']} (v{meta['version']})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Versioned model registry")
    p.add_argument("--registry", default=DEFAULT_REGISTRY, help="registry directory")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list", help="list available versions")
    sp.add_argument("--name", help="filter by model name")
    sp.set_defaults(func=_cmd_list)

    sp = sub.add_parser("load", help="load a model (latest unless --version given)")
    sp.add_argument("name")
    sp.add_argument("--version", type=int)
    sp.set_defaults(func=_cmd_load)

    sp = sub.add_parser("demo", help="save a sample model to try things out")
    sp.add_argument("--name", default="demo")
    sp.set_defaults(func=_cmd_demo)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except RegistryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
