"""A small spaCy NER service that extracts entities from a text file."""

import argparse
import json
import sys
from pathlib import Path

import spacy


MODEL_NAME = "en_core_web_sm"


def load_model(model_name: str = MODEL_NAME):
    """Load the spaCy English pipeline."""
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' is not installed. "
            f"Install it with: python -m spacy download {model_name}"
        ) from exc


def extract_entities(input_path: Path, nlp) -> list[dict]:
    """Read a UTF-8 text file and return detected entities with character offsets."""
    text = input_path.read_text(encoding="utf-8")
    doc = nlp(text)

    return [
        {
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
        }
        for ent in doc.ents
    ]


def run(input_path: Path, output_path: Path, model_name: str = MODEL_NAME) -> None:
    """Extract entities and write them to a JSON file."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    nlp = load_model(model_name)
    entities = extract_entities(input_path, nlp)

    result = {
        "input_file": str(input_path),
        "model": model_name,
        "entity_count": len(entities),
        "entities": entities,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Extracted {len(entities)} entities.")
    print(f"JSON saved to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract named entities from a text file and save them as JSON."
    )
    parser.add_argument("input", type=Path, help="Path to the input .txt file")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("entities.json"),
        help="Path for the output JSON file (default: entities.json)",
    )
    parser.add_argument(
        "--model", default=MODEL_NAME,
        help=f"spaCy model to load (default: {MODEL_NAME})",
    )
    args = parser.parse_args()

    try:
        run(args.input, args.output, args.model)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
