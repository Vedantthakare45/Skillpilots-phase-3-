"""Command-line interface for the NER service.

Examples
--------
python cli.py article.txt -o entities.json
python cli.py notes/ -o out/entities.json              # every .txt file in the folder
python cli.py a.txt b.txt --labels PERSON ORG GPE      # only these entity types
python cli.py article.txt -o -                         # print the JSON to the screen
"""

import argparse
import sys
from typing import Optional, Sequence

import ner


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract named entities from text files into JSON.")
    p.add_argument("inputs", nargs="+", help="text files and/or folders containing .txt files")
    p.add_argument("-o", "--output", default="entities.json",
                   help="output JSON file ('-' prints to the screen; default: entities.json)")
    p.add_argument("--model", default=ner.DEFAULT_MODEL, help=f"spaCy model (default: {ner.DEFAULT_MODEL})")
    p.add_argument("--labels", nargs="+", default=None, metavar="LABEL",
                   help="keep only these entity labels, e.g. PERSON ORG GPE DATE MONEY")
    p.add_argument("--encoding", default=ner.DEFAULT_ENCODING, help="input file encoding")
    p.add_argument("--chunk-size", type=int, default=ner.DEFAULT_CHUNK_SIZE,
                   help="characters processed per spaCy call (for very large files)")
    p.add_argument("--compact", action="store_true", help="write compact JSON instead of indented")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        nlp = ner.load_model(args.model)
        results = ner.process_files(nlp, args.inputs, args.labels, args.encoding, args.chunk_size)
    except (RuntimeError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    output = ner.build_output(args.model, results, args.labels)
    indent = None if args.compact else 2
    if args.output == "-":
        print(ner.to_json_string(output, indent))
    else:
        ner.write_json(output, args.output, indent)
        print(f"Processed {len(results)} file(s), found {output['total_entities']} entities "
              f"-> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
