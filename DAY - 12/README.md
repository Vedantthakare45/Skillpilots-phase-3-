# NER Service: text files to JSON entities

A small command-line service that reads text files, finds **named entities** (people, organisations, places, dates, money...) with spaCy's `en_core_web_sm` model, and writes them to a JSON file with their text, label and start/end character offsets.

## Files

| File | Purpose |
|------|---------|
| `ner.py` | Core functions: load the model, read files, extract entities, write JSON |
| `cli.py` | Command-line interface |
| `test_ner.py` | pytest suite |
| `sample.txt` | Example input |
| `requirements.txt` | Dependencies |

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm     # the model is installed separately
```

## Usage

```bash
python cli.py sample.txt -o entities.json             # one file
python cli.py a.txt b.txt -o entities.json            # several files
python cli.py notes/ -o out/entities.json             # every .txt file in a folder
python cli.py sample.txt --labels PERSON ORG GPE      # keep only these entity types
python cli.py sample.txt -o -                         # print the JSON instead of writing a file
```

| Option | Default | Meaning |
|---|---|---|
| `inputs` | required | text files and/or folders with `.txt` files |
| `-o`, `--output` | `entities.json` | output file (`-` prints to the screen); folders are created if needed |
| `--labels` | all | keep only these labels (case-insensitive) |
| `--model` | `en_core_web_sm` | any installed spaCy pipeline with an NER component |
| `--encoding` | `utf-8-sig` | input encoding (plain UTF-8 and UTF-8 with BOM both work) |
| `--chunk-size` | 100000 | characters processed per spaCy call |
| `--compact` | off | compact instead of indented JSON |

A short summary goes to the error stream; the exit code is 1 with an `error:` message if an input is missing, a file has the wrong encoding, or spaCy or the model is not installed.

## Output format

```json
{
  "model": "en_core_web_sm",
  "spacy_version": "3.7.2",
  "label_filter": null,
  "total_entities": 3,
  "label_counts": {"ORG": 1, "GPE": 1, "MONEY": 1},
  "files": [
    {
      "file": "sample.txt",
      "characters": 312,
      "entity_count": 3,
      "entities": [
        {"text": "Apple",       "label": "ORG",   "start": 0,  "end": 5},
        {"text": "U.K.",        "label": "GPE",   "start": 27, "end": 31},
        {"text": "$1 billion",  "label": "MONEY", "start": 44, "end": 54}
      ]
    }
  ]
}
```

(Illustrative: the exact entities found depend on the model version.)

`start` and `end` are **character offsets** into the text exactly as stored in the file: `text[start:end]` is the entity text. Line endings are not normalised, so offsets also match the file when it uses Windows `\r\n` line breaks.

## Use as a library

```python
import ner

nlp = ner.load_model()                                         # en_core_web_sm
results = ner.process_files(nlp, ["sample.txt"], labels=["ORG"])
ner.write_json(ner.build_output("en_core_web_sm", results, ["ORG"]), "entities.json")

entities = ner.extract_entities(nlp, "Tim Cook visited London.")   # list of Entity(text, label, start, end)
```

## How it handles large files

spaCy refuses texts over 1,000,000 characters by default. The service splits long texts into chunks of up to 100,000 characters, cutting at line breaks (or at spaces if a line is very long), and adds each chunk's position back to the offsets, so the results are in original-file coordinates. An entity that would span a cut is the only thing that can be affected, which is why cuts prefer line breaks.

## Tests

```bash
pytest -q
```

The logic is tested with a stand-in model (no download needed): offsets, chunking across boundaries, label filtering, BOM / CRLF / non-UTF-8 files, folder expansion, JSON output and the command line. Tests named `test_real_*` use the real `en_core_web_sm` model and are skipped if it is not installed.
