#!/usr/bin/env python3
"""Generate SHAP explanation plots and a short HTML report for the saved model.

Steps:
  1. Load the trained model (from the registry) and the test dataset
  2. Initialise a shap.Explainer for the model
  3. Calculate SHAP values for the test set
  4. Create a summary bar plot and dependence plots for the top features
  5. Save the plots as PNG files and write an HTML report that links them

Usage:
    python shap_report.py                       # latest diabetes-regressor -> reports/shap/
    python shap_report.py --top 5 --out my_report
    python shap_report.py --name diabetes-regressor --version 1

If the `shap` package is not installed, linear models (such as the Ridge model
used here) fall back to the exact closed-form SHAP values for linear models,
which equal shap.LinearExplainer's output for independent features.
Other model types require `pip install shap`.
"""

import argparse
import html
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: render straight to files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import train_model  # noqa: E402
from model_registry import DEFAULT_REGISTRY, RegistryError, load_model  # noqa: E402

DEFAULT_OUT = "reports/shap"


# --------------------------------------------------------------------------
# Step 1: load model + test dataset
# --------------------------------------------------------------------------
def load_model_and_data(registry_dir=DEFAULT_REGISTRY, name=train_model.MODEL_NAME, version=None):
    """Return (model, metadata, X_train, X_test, feature_names).

    The test set is rebuilt with the same deterministic split used for training.
    """
    model, meta = load_model(name, version, registry_dir)
    X, y, data_features = train_model.load_data()
    X_train, X_test, _, _ = train_model.split_data(X, y)
    feature_names = meta.get("parameters", {}).get("feature_names") or data_features
    n_expected = getattr(model, "n_features_in_", X.shape[1])
    if n_expected != X.shape[1] or len(feature_names) != X.shape[1]:
        raise ValueError(
            f"Model expects {n_expected} features but the test dataset has {X.shape[1]}; "
            "this report only supports models trained on the diabetes dataset."
        )
    return model, meta, X_train, X_test, list(feature_names)


# --------------------------------------------------------------------------
# Steps 2 + 3: explainer and SHAP values
# --------------------------------------------------------------------------
def compute_shap_values(model, X_background, X_test):
    """Return (shap_values[n, features], expected_value, backend_description)."""
    try:
        import shap
    except ImportError:
        shap = None

    if shap is not None:
        explainer = shap.Explainer(model, X_background)  # Step 2
        explanation = explainer(X_test)  # Step 3
        values = np.asarray(explanation.values, dtype=float)
        base = float(np.mean(explanation.base_values))
        backend = f"shap {shap.__version__}"
    else:
        if not (hasattr(model, "coef_") and np.ndim(model.coef_) == 1):
            raise RuntimeError(
                "The 'shap' package is required to explain this kind of model. "
                "Install it with: pip install shap"
            )
        # Exact SHAP values for a linear model with independent features.
        background_mean = np.asarray(X_background, dtype=float).mean(axis=0)
        values = (np.asarray(X_test, dtype=float) - background_mean) * model.coef_
        base = float(model.predict(background_mean.reshape(1, -1))[0])
        backend = "exact linear SHAP (shap package not installed)"

    if values.ndim != 2 or values.shape != np.shape(X_test):
        raise ValueError(f"Unexpected SHAP values shape {values.shape}; expected {np.shape(X_test)}.")
    return values, base, backend


def additivity_error(model, X_test, values, base):
    """Max |(base + sum of SHAP values) - model prediction|; ~0 when values are correct."""
    return float(np.max(np.abs(base + values.sum(axis=1) - model.predict(X_test))))


def rank_features(values, feature_names):
    """Return [(feature_name, column_index, mean_abs_shap)] sorted most important first."""
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[::-1]
    return [(feature_names[i], int(i), float(importance[i])) for i in order]


# --------------------------------------------------------------------------
# Step 4 + 5a: plots saved as PNG
# --------------------------------------------------------------------------
def plot_summary_bar(ranking, path):
    names = [r[0] for r in ranking][::-1]
    vals = [r[2] for r in ranking][::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.5))
    ax.barh(names, vals, color="#4c6ef5")
    ax.set_xlabel("Mean |SHAP value| (average impact on prediction)")
    ax.set_title("Feature importance (SHAP summary)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dependence(X_test, values, feature_index, feature_name, path):
    x, s = X_test[:, feature_index], values[:, feature_index]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(x, s, s=18, alpha=0.7, color="#4c6ef5")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel(f"{feature_name} (feature value)")
    ax.set_ylabel(f"SHAP value for {feature_name}")
    ax.set_title(f"Dependence plot: {feature_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower() or "feature"


# --------------------------------------------------------------------------
# Step 5b: HTML report
# --------------------------------------------------------------------------
def write_html(path, meta, backend, n_samples, max_err, ranking, bar_file, dep_files):
    e = html.escape
    rows = "\n".join(
        f"<tr><td>{i}</td><td>{e(name)}</td><td>{imp:.3f}</td></tr>"
        for i, (name, _, imp) in enumerate(ranking, 1)
    )
    deps = "\n".join(
        f'<figure><img src="{e(f)}" alt="Dependence plot for {e(n)}"><figcaption>{e(n)}</figcaption></figure>'
        for n, f in dep_files
    )
    metrics = ", ".join(f"{e(str(k))}={e(str(v))}" for k, v in meta.get("metrics", {}).items()) or "n/a"
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SHAP report - {e(meta['name'])} v{e(str(meta['version']))}</title>
<style>
 body {{ font-family: system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
 table {{ border-collapse: collapse; margin: 1rem 0; }}
 td, th {{ border: 1px solid #ccc; padding: 4px 10px; text-align: left; }}
 img {{ max-width: 100%; height: auto; }}
 .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; }}
 figure {{ margin: 0; }} figcaption {{ text-align: center; color: #555; }}
 .meta {{ color: #555; }}
</style></head><body>
<h1>SHAP explanation report</h1>
<p class="meta">Model: <b>{e(meta['name'])}</b> v{e(str(meta['version']))} ({e(meta['model_type'])}) &middot;
 test metrics: {metrics}<br>
 Explained {n_samples} test samples &middot; backend: {e(backend)} &middot;
 additivity check (max error): {max_err:.2e}</p>
<h2>Summary: which features matter most</h2>
<p>Average absolute SHAP value per feature: how much each feature moves the prediction, on average.</p>
<img src="{e(bar_file)}" alt="SHAP summary bar plot">
<table><tr><th>Rank</th><th>Feature</th><th>Mean |SHAP|</th></tr>
{rows}
</table>
<h2>Dependence plots: top {len(dep_files)} features</h2>
<p>Each point is one test sample: feature value (x) against its SHAP contribution to the prediction (y).</p>
<div class="grid">
{deps}
</div>
</body></html>
"""
    Path(path).write_text(doc, encoding="utf-8")


# --------------------------------------------------------------------------
# Orchestration + CLI
# --------------------------------------------------------------------------
def generate_report(registry_dir=DEFAULT_REGISTRY, name=train_model.MODEL_NAME, version=None,
                    out_dir=DEFAULT_OUT, top_n=3):
    """Run all five steps. Returns a dict describing what was written."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    model, meta, X_train, X_test, feature_names = load_model_and_data(registry_dir, name, version)
    values, base, backend = compute_shap_values(model, X_train, X_test)
    max_err = additivity_error(model, X_test, values, base)
    if max_err > 1e-3:
        raise RuntimeError(f"SHAP values do not add up to the model's predictions (max error {max_err:.4g}).")

    ranking = rank_features(values, feature_names)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bar_file = "summary_bar.png"
    plot_summary_bar(ranking, out / bar_file)

    dep_files = []
    for feat, idx, _ in ranking[:top_n]:
        fname = f"dependence_{_slug(feat)}.png"
        plot_dependence(X_test, values, idx, feat, out / fname)
        dep_files.append((feat, fname))

    report = out / "report.html"
    write_html(report, meta, backend, len(X_test), max_err, ranking, bar_file, dep_files)
    return {
        "report": str(report),
        "summary_plot": str(out / bar_file),
        "dependence_plots": [str(out / f) for _, f in dep_files],
        "backend": backend,
        "top_features": [r[0] for r in ranking[:top_n]],
        "max_additivity_error": max_err,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate a SHAP report for the saved model")
    p.add_argument("--registry", default=DEFAULT_REGISTRY, help="registry directory")
    p.add_argument("--name", default=train_model.MODEL_NAME, help="model name in the registry")
    p.add_argument("--version", type=int, help="model version (default: latest)")
    p.add_argument("--out", default=DEFAULT_OUT, help="output directory")
    p.add_argument("--top", type=int, default=3, help="number of dependence plots")
    args = p.parse_args(argv)
    try:
        result = generate_report(args.registry, args.name, args.version, args.out, args.top)
    except RegistryError as e:
        print(f"error: {e}\nRun `python train_model.py` first.", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Backend: {result['backend']}")
    print(f"Top features: {', '.join(result['top_features'])}")
    print(f"Report: {result['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
