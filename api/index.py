"""
Vercel serverless entry point for the NIDS Flask UI.

This wrapper imports the original Flask `app` from `web_app.py` (which is
left untouched per project constraints) and then OVERRIDES the heavy ML
routes with lightweight, presentation-friendly "demo mode" handlers.

Why the overrides?
    PyTorch + pandas + scikit-learn weigh in at ~800 MB on disk, which is
    far above Vercel's 250 MB unzipped serverless function size limit.
    Bundling the full ML pipeline into a serverless function is therefore
    not feasible. The original `web_app.py` is preserved as-is so that
    running `python web_app.py` locally still gives the full
    train/evaluate/predict experience.

This deployment showcases the redesigned UI, downloads the bundled sample
CSV, and clearly explains the demo-mode limitation when users submit
the predict / evaluate forms.
"""

import os
import sys

# Make the project root importable so we can `from web_app import app`.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Flask must be present in the lambda; everything else is optional.
from flask import render_template  # noqa: E402

# Importing web_app registers all original routes onto its `app` instance.
# Because the ML libraries are only loaded inside `_lazy_ml_imports`, this
# import itself does NOT pull in torch / pandas / scikit-learn.
from web_app import app  # noqa: E402


_DEMO_NOTE = (
    "This Vercel deployment runs in UI demo mode. The full PyTorch "
    "inference pipeline (~800 MB of dependencies) does not fit inside "
    "Vercel's serverless function size limit. To run real predictions, "
    "clone the repo and execute `python web_app.py` locally."
)


def _demo_predict():
    return render_template(
        "index.html",
        output="",
        error=_DEMO_NOTE,
        prediction=None,
    )


def _demo_evaluate():
    return render_template(
        "index.html",
        output=_DEMO_NOTE,
        error="",
        prediction=None,
    )


def _demo_train():
    return render_template(
        "index.html",
        output=_DEMO_NOTE,
        error="",
        prediction=None,
    )


# Replace the heavy view functions registered by web_app.py with demo handlers.
# This does NOT modify web_app.py — we just rebind the dispatch targets.
app.view_functions["predict_route"] = _demo_predict
app.view_functions["evaluate_route"] = _demo_evaluate
app.view_functions["train_route"] = _demo_train


# Vercel's @vercel/python builder expects an importable WSGI/ASGI callable
# named `app` (or a request handler). Flask `app` satisfies that.
