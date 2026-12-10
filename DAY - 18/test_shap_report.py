import numpy as np
import pytest

import shap_report
import train_model


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    d = tmp_path_factory.mktemp("reg")
    train_model.run(registry_dir=str(d))
    return str(d)


def test_shap_values_add_up_to_predictions(registry):
    model, meta, X_train, X_test, names = shap_report.load_model_and_data(registry)
    values, base, backend = shap_report.compute_shap_values(model, X_train, X_test)
    assert values.shape == X_test.shape
    assert shap_report.additivity_error(model, X_test, values, base) < 1e-6
    assert backend


def test_rank_features_sorted_descending():
    values = np.array([[1.0, -5.0, 0.1], [1.0, 5.0, -0.1]])
    ranking = shap_report.rank_features(values, ["a", "b", "c"])
    assert [r[0] for r in ranking] == ["b", "a", "c"]
    assert ranking[0][2] == pytest.approx(5.0)


def test_unsupported_model_without_shap_raises(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_shap(name, *a, **k):
        if name == "shap":
            raise ImportError
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_shap)

    class Opaque:
        def predict(self, X):
            return np.zeros(len(X))

    with pytest.raises(RuntimeError, match="pip install shap"):
        shap_report.compute_shap_values(Opaque(), np.zeros((5, 2)), np.zeros((3, 2)))


def test_generate_report_creates_pngs_and_html(registry, tmp_path):
    result = shap_report.generate_report(registry_dir=registry, out_dir=str(tmp_path), top_n=2)
    files = {p.name for p in tmp_path.iterdir()}
    assert {"summary_bar.png", "report.html"} <= files
    assert len([f for f in files if f.startswith("dependence_")]) == 2
    for png in [result["summary_plot"], *result["dependence_plots"]]:
        with open(png, "rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"
    page = (tmp_path / "report.html").read_text()
    assert "summary_bar.png" in page
    for feat in result["top_features"]:
        assert feat in page


def test_cli_missing_model_returns_error(tmp_path, capsys):
    code = shap_report.main(["--registry", str(tmp_path / "none"), "--out", str(tmp_path / "o")])
    assert code == 1
    assert "train_model.py" in capsys.readouterr().err


def test_top_n_validation(registry, tmp_path):
    with pytest.raises(ValueError):
        shap_report.generate_report(registry_dir=registry, out_dir=str(tmp_path), top_n=0)
