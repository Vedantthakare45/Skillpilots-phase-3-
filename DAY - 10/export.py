"""Step 5: save the tokenizer and the model so they can be used later for inference."""

import json
import os
from typing import Any, Dict

from tokenizer import TextTokenizer

MODEL_FILE = "model.keras"
TOKENIZER_FILE = "tokenizer.json"
CONFIG_FILE = "config.json"


def save_artifacts(model, tokenizer: TextTokenizer, output_dir: str,
                   config: Dict[str, Any]) -> Dict[str, Any]:
    """Write model.keras, tokenizer.json and config.json (settings + class names) to `output_dir`.

    The three files belong together: the model only understands the ids produced
    by exactly this tokenizer.
    """
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, MODEL_FILE)
    model.save(model_path)
    tokenizer.save(os.path.join(output_dir, TOKENIZER_FILE))
    with open(os.path.join(output_dir, CONFIG_FILE), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return {"model_path": model_path, "size_mb": os.path.getsize(model_path) / (1024 * 1024)}
