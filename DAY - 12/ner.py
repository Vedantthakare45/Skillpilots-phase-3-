"""Small NER service: read text files, find named entities with spaCy, collect them as JSON.

Library use:
    from ner import load_model, process_files, build_output, write_json
    nlp = load_model()                                   # en_core_web_sm
    results = process_files(nlp, ["article.txt"])
    write_json(build_output("en_core_web_sm", results), "entities.json")

Offsets are CHARACTER offsets into the text exactly as stored in the file (line
endings are not normalised), so  text[start:end] == entity text  always holds.
"""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import spacy
except ImportError:  # reported with a helpful message by load_model()
    spacy = None

DEFAULT_MODEL = "en_core_web_sm"
DEFAULT_CHUNK_SIZE = 100_000   # characters processed per spaCy call (spaCy's own limit is 1,000,000)
DEFAULT_ENCODING = "utf-8-sig"  # reads plain UTF-8 and UTF-8 with a BOM


@dataclass(frozen=True)
class Entity:
    """One named entity: its text, label (e.g. ORG, PERSON) and character offsets."""

    text: str
    label: str
    start: int   # index of the first character
    end: int     # index just after the last character


# --------------------------------------------------------------------------- #
# Step 1: load the model
# --------------------------------------------------------------------------- #
def load_model(name: str = DEFAULT_MODEL):
    """Load a spaCy pipeline (default: en_core_web_sm) with clear errors if something is missing."""
    if spacy is None:
        raise RuntimeError("spaCy is not installed. Run: pip install spacy")
    try:
        return spacy.load(name)
    except OSError as err:
        raise RuntimeError(
            f"spaCy model '{name}' is not installed. Run: python -m spacy download {name}"
        ) from err


# --------------------------------------------------------------------------- #
# Step 2: read input text
# --------------------------------------------------------------------------- #
def collect_input_files(paths: Sequence[str]) -> List[Path]:
    """Expand the given paths: files are kept, folders contribute their *.txt files (sorted)."""
    files: List[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
            if not found:
                raise ValueError(f"Folder '{raw}' contains no .txt files.")
            files.extend(found)
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Input not found: {raw}")
    return list(dict.fromkeys(files))   # remove duplicates, keep order


def read_text(path: os.PathLike, encoding: str = DEFAULT_ENCODING) -> str:
    """Read a text file without changing its line endings (keeps offsets exact)."""
    try:
        with open(path, encoding=encoding, newline="") as f:
            return f.read()
    except UnicodeDecodeError as err:
        raise ValueError(
            f"'{path}' is not valid {encoding}. Try another encoding, e.g. --encoding latin-1"
        ) from err


# --------------------------------------------------------------------------- #
# Step 3: find entities
# --------------------------------------------------------------------------- #
def iter_chunks(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> List[Tuple[int, str]]:
    """Split `text` into (offset, chunk) pieces of at most `chunk_size` characters.

    Pieces cover the whole text without gaps or overlaps. Cuts are made at a line
    break if possible, otherwise at a space, otherwise at the size limit.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    chunks: List[Tuple[int, str]] = []
    pos, n = 0, len(text)
    while pos < n:
        end = min(pos + chunk_size, n)
        if end < n:
            cut = text.rfind("\n", pos, end)
            if cut <= pos:
                cut = text.rfind(" ", pos, end)
            if cut > pos:
                end = cut + 1
        chunks.append((pos, text[pos:end]))
        pos = end
    return chunks


def extract_entities(nlp, text: str, labels: Optional[Sequence[str]] = None,
                     chunk_size: int = DEFAULT_CHUNK_SIZE) -> List[Entity]:
    """Run the model over `text` and return its entities in order, with offsets into `text`.

    labels: keep only these entity labels (case-insensitive), e.g. ["PERSON", "ORG"].
    Long texts are processed in chunks so spaCy's length limit is never hit.
    """
    if not text.strip():
        return []
    size = max(1, min(chunk_size, getattr(nlp, "max_length", chunk_size) - 1))
    wanted = {label.upper() for label in labels} if labels else None

    chunks = iter_chunks(text, size)
    entities: List[Entity] = []
    for (offset, _), doc in zip(chunks, nlp.pipe(chunk for _, chunk in chunks)):
        for ent in doc.ents:
            if wanted is not None and ent.label_ not in wanted:
                continue
            entities.append(Entity(ent.text, ent.label_, offset + ent.start_char, offset + ent.end_char))
    return entities


def process_file(nlp, path: os.PathLike, labels: Optional[Sequence[str]] = None,
                 encoding: str = DEFAULT_ENCODING, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Dict[str, Any]:
    """Read one file and return its entities as a JSON-ready dict."""
    text = read_text(path, encoding)
    entities = extract_entities(nlp, text, labels, chunk_size)
    return {
        "file": str(path),
        "characters": len(text),
        "entity_count": len(entities),
        "entities": [asdict(e) for e in entities],
    }


def process_files(nlp, paths: Sequence[str], labels: Optional[Sequence[str]] = None,
                  encoding: str = DEFAULT_ENCODING, chunk_size: int = DEFAULT_CHUNK_SIZE) -> List[Dict[str, Any]]:
    """Process several files and/or folders of .txt files."""
    return [process_file(nlp, f, labels, encoding, chunk_size) for f in collect_input_files(paths)]


# --------------------------------------------------------------------------- #
# Step 4: write JSON
# --------------------------------------------------------------------------- #
def build_output(model_name: str, results: List[Dict[str, Any]],
                 labels: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Wrap per-file results with run information and per-label counts."""
    counts: Dict[str, int] = {}
    for result in results:
        for ent in result["entities"]:
            counts[ent["label"]] = counts.get(ent["label"], 0) + 1
    ordered = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return {
        "model": model_name,
        "spacy_version": getattr(spacy, "__version__", "unknown"),
        "label_filter": [label.upper() for label in labels] if labels else None,
        "total_entities": sum(ordered.values()),
        "label_counts": ordered,
        "files": results,
    }


def to_json_string(data: Dict[str, Any], indent: Optional[int] = 2) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False)


def write_json(data: Dict[str, Any], path: os.PathLike, indent: Optional[int] = 2) -> None:
    """Write `data` as UTF-8 JSON, creating the parent folder if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_json_string(data, indent) + "\n")
