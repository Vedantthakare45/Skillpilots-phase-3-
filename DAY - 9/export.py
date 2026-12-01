"""Export the trained model plus everything needed to use it later."""

import json
import os
from typing import Any, Dict


def export_model(model, output_dir: str, class_names: list, config: Dict[str, Any],
                 saved_model: bool = False) -> Dict[str, Any]:
    """Save the model (.keras), class names and config; optionally a TF SavedModel.

    The model expects images that were preprocessed with the base model's
    preprocess_input; config.json records which base model that is so that
    predict.py can apply the same preprocessing.
    """
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "final_model.keras")
    model.save(model_path)

    with open(os.path.join(output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    result: Dict[str, Any] = {
        "model_path": model_path,
        "size_mb": os.path.getsize(model_path) / (1024 * 1024),
    }
    if saved_model:
        sm_path = os.path.join(output_dir, "saved_model")
        model.export(sm_path)  # TensorFlow SavedModel, e.g. for TF Serving
        result["saved_model_path"] = sm_path
    return result
