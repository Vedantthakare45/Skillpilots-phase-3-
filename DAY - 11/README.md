# Text Named Entity Recognition (NER) Service

A small command-line Python project that reads a text file, detects named entities
with spaCy's pre-trained `en_core_web_sm` model, and writes the results to a JSON file.

## Features

- Loads spaCy's `en_core_web_sm` English model.
- Reads UTF-8 text from a file.
- Detects named entities such as people, organizations, locations, dates, and money.
- Stores each entity's text, entity label, and character offsets.
- Accepts input and output file paths from the command line.

## Project structure

```text
ner_text_extractor/
├── ner_service.py
├── requirements.txt
├── sample_input.txt
├── .gitignore
└── README.md
```

## Requirements

- Python 3.9 or newer
- pip

## Setup

It is recommended to create a virtual environment.

### Windows

```bash
py -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the Python dependency:

```bash
python -m pip install -r requirements.txt
```

Download the spaCy model:

```bash
python -m spacy download en_core_web_sm
```

## Run the project

Run the sample file and save the output as `entities.json`:

```bash
python ner_service.py sample_input.txt
```

Choose a different output path:

```bash
python ner_service.py sample_input.txt --output output/entities.json
```

The CLI also accepts the short option:

```bash
python ner_service.py sample_input.txt -o entities.json
```

## Example JSON output

The exact entities depend on the spaCy model version. The output has this structure:

```json
{
    "input_file": "sample_input.txt",
    "model": "en_core_web_sm",
    "entity_count": 2,
    "entities": [
        {
            "text": "Steve Jobs",
            "label": "PERSON",
            "start": 25,
            "end": 35
        },
        {
            "text": "Cupertino",
            "label": "GPE",
            "start": 75,
            "end": 84
        }
    ]
}
```

`start` and `end` are character offsets into the original input text.
The `end` offset is exclusive, following spaCy's character-offset convention.
The example above is illustrative; actual output may contain more entities.

## Common entity labels

| Label | Meaning |
|---|---|
| `PERSON` | People |
| `ORG` | Companies, agencies, and institutions |
| `GPE` | Countries, cities, and states |
| `DATE` | Dates or periods |
| `MONEY` | Monetary values |
| `PRODUCT` | Products |
| `EVENT` | Named events |

## How it works

1. The command-line interface receives an input text path and an output JSON path.
2. `load_model()` loads `en_core_web_sm`.
3. The input text is read as UTF-8.
4. spaCy processes the text and identifies named entities.
5. The program collects each entity's text, label, start offset, and end offset.
6. The collected data is written to a formatted JSON file.

## Troubleshooting

**Model not found**

Run:

```bash
python -m spacy download en_core_web_sm
```

Make sure the command uses the same Python environment in which you installed spaCy.

**Input file not found**

Check that the input path is correct. Relative paths are resolved from the directory
where you run the command.

**No entities detected**

Try a longer text containing clear names of people, organizations, locations, or dates.
The model may not recognize every entity, and its predictions are not guaranteed to be correct.

## Notes

- This is a small educational/demo NER project, not a production-grade API service.
- The model is English-focused.
- Entity recognition is statistical, so results can vary by model version and text.
