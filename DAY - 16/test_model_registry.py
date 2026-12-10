import json
import re

import pytest

from model_registry import (
    CorruptModelError,
    IncompatibleVersionError,
    ModelNotFoundError,
    load_model,
    save_model,
)


def _save(tmp_path, name="m", model=None, **kw):
    return save_model(model if model is not None else {"w": [1, 2, 3]}, name, "Dummy",
                      registry_dir=str(tmp_path), **kw)


def test_save_creates_model_and_metadata_files(tmp_path):
    meta = _save(tmp_path, parameters={"a": 1}, metrics={"acc": 0.9})
    assert re.fullmatch(r"m_\d{8}_v1\.pkl", meta["model_file"])
    assert (tmp_path / meta["model_file"]).is_file()
    assert (tmp_path / meta["model_file"].replace(".pkl", ".json")).is_file()


def test_metadata_contents(tmp_path):
    meta = _save(tmp_path, parameters={"a": 1}, metrics={"acc": 0.9})
    on_disk = json.loads((tmp_path / meta["model_file"].replace(".pkl", ".json")).read_text())
    assert on_disk["model_type"] == "Dummy"
    assert on_disk["parameters"] == {"a": 1}
    assert on_disk["metrics"] == {"acc": 0.9}
    assert on_disk["version"] == 1
    assert len(on_disk["sha256"]) == 64


def test_version_auto_increments_per_name(tmp_path):
    assert _save(tmp_path, "a")["version"] == 1
    assert _save(tmp_path, "a")["version"] == 2
    assert _save(tmp_path, "b")["version"] == 1


def test_roundtrip_serialization(tmp_path):
    original = {"weights": [0.1, 0.2], "bias": 3}
    _save(tmp_path, model=original)
    loaded, meta = load_model("m", registry_dir=str(tmp_path))
    assert loaded == original
    assert meta["version"] == 1


def test_load_latest_and_specific_version(tmp_path):
    _save(tmp_path, model="first")
    _save(tmp_path, model="second")
    assert load_model("m", registry_dir=str(tmp_path))[0] == "second"
    assert load_model("m", 1, registry_dir=str(tmp_path))[0] == "first"


@pytest.mark.parametrize("bad", ["", "has space", "under_score", "-lead", "a/b"])
def test_invalid_names_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        _save(tmp_path, bad)


def test_missing_registry_and_model(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model("m", registry_dir=str(tmp_path / "nope"))
    with pytest.raises(ModelNotFoundError):
        load_model("m", registry_dir=str(tmp_path))


def test_missing_version(tmp_path):
    _save(tmp_path)
    with pytest.raises(ModelNotFoundError):
        load_model("m", 9, registry_dir=str(tmp_path))


def test_missing_model_file(tmp_path):
    meta = _save(tmp_path)
    (tmp_path / meta["model_file"]).unlink()
    with pytest.raises(ModelNotFoundError):
        load_model("m", registry_dir=str(tmp_path))


def test_incompatible_schema_version(tmp_path):
    meta = _save(tmp_path)
    path = tmp_path / meta["model_file"].replace(".pkl", ".json")
    data = json.loads(path.read_text())
    data["schema_version"] = 99
    path.write_text(json.dumps(data))
    with pytest.raises(IncompatibleVersionError):
        load_model("m", registry_dir=str(tmp_path))


def test_checksum_mismatch_detected(tmp_path):
    meta = _save(tmp_path)
    with (tmp_path / meta["model_file"]).open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(CorruptModelError):
        load_model("m", registry_dir=str(tmp_path))


def test_corrupt_metadata_is_skipped(tmp_path):
    (tmp_path / "m_20260101_v1.json").write_text("{not json")
    with pytest.raises(ModelNotFoundError):
        load_model("m", registry_dir=str(tmp_path))
