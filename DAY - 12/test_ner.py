"""Tests for the NER service.

The logic is tested with a small stand-in for a spaCy pipeline, so no model download
is needed. Tests named test_real_* use the real en_core_web_sm model and are skipped
if spaCy or the model is not installed.
"""

import json
import re
import types

import pytest

import cli
import ner

# Words the fake model "knows", with their labels.
KNOWN = {"Apple": "ORG", "Microsoft": "ORG", "London": "GPE", "Berlin": "GPE", "Alice": "PERSON"}
WORD = re.compile(r"[A-Za-z]+")


class FakeEnt:
    def __init__(self, text, label, start, end):
        self.text, self.label_, self.start_char, self.end_char = text, label, start, end


class FakeDoc:
    def __init__(self, text):
        self.ents = [FakeEnt(m.group(), KNOWN[m.group()], m.start(), m.end())
                     for m in WORD.finditer(text) if m.group() in KNOWN]


class FakeNLP:
    """Finds the KNOWN words; mimics nlp.pipe() and nlp.max_length."""

    def __init__(self, max_length=1_000_000):
        self.max_length = max_length
        self.calls = 0

    def pipe(self, texts):
        for t in texts:
            self.calls += 1
            assert len(t) <= self.max_length
            yield FakeDoc(t)


def as_tuples(entities):
    return [(e.text, e.label, e.start, e.end) for e in entities]


# ---------- iter_chunks ----------
def test_chunks_cover_text_exactly_without_gaps_or_overlap():
    text = "alpha beta gamma\ndelta epsilon zeta eta\ntheta iota kappa lambda mu nu xi omicron"
    for size in (5, 10, 17, 40, 1000):
        chunks = ner.iter_chunks(text, size)
        assert "".join(c for _, c in chunks) == text
        pos = 0
        for offset, chunk in chunks:
            assert offset == pos and len(chunk) <= size
            pos += len(chunk)


def test_chunks_prefer_line_breaks():
    chunks = ner.iter_chunks("one two\nthree four\nfive", 12)
    assert [c for _, c in chunks] == ["one two\n", "three four\n", "five"]


def test_chunks_fall_back_to_spaces_then_hard_split():
    pieces = [c for _, c in ner.iter_chunks("aaa bbb ccc ddd", 6)]
    assert pieces == ["aaa ", "bbb ", "ccc ", "ddd"]               # cut after spaces, never mid-word
    hard = ner.iter_chunks("x" * 25, 10)                           # no spaces: cut at the size limit
    assert [len(c) for _, c in hard] == [10, 10, 5]


def test_chunks_single_chunk_and_empty_text():
    assert ner.iter_chunks("short", 100) == [(0, "short")]
    assert ner.iter_chunks("", 100) == []


def test_chunk_size_must_be_positive():
    with pytest.raises(ValueError):
        ner.iter_chunks("text", 0)


# ---------- extract_entities ----------
def test_entities_have_text_label_and_exact_offsets():
    text = "Alice joined Apple in London."
    ents = ner.extract_entities(FakeNLP(), text)
    assert as_tuples(ents) == [("Alice", "PERSON", 0, 5), ("Apple", "ORG", 13, 18), ("London", "GPE", 22, 28)]
    assert all(text[e.start:e.end] == e.text for e in ents)


def test_offsets_stay_correct_across_chunks():
    text = ("Apple builds things.\n" * 30) + "Then Alice flew to Berlin and London.\n" + ("filler words\n" * 30)
    nlp = FakeNLP()
    ents = ner.extract_entities(nlp, text, chunk_size=64)
    assert nlp.calls > 5                                         # really was split
    assert len(ents) == 30 + 3
    assert all(text[e.start:e.end] == e.text for e in ents)
    assert [e.start for e in ents] == sorted(e.start for e in ents)


def test_chunked_and_unchunked_results_are_identical():
    text = "Alice and Apple\nmet in London\nand Berlin with Microsoft\n" * 20
    assert (as_tuples(ner.extract_entities(FakeNLP(), text, chunk_size=50))
            == as_tuples(ner.extract_entities(FakeNLP(), text, chunk_size=10_000)))


def test_chunks_respect_the_models_max_length():
    nlp = FakeNLP(max_length=40)                                  # FakeNLP asserts chunk <= max_length
    ents = ner.extract_entities(nlp, "Apple and London and Berlin and Alice " * 5, chunk_size=10_000)
    assert len(ents) == 20


def test_label_filter_is_case_insensitive():
    text = "Alice joined Apple in London."
    assert [e.text for e in ner.extract_entities(FakeNLP(), text, labels=["org", "GPE"])] == ["Apple", "London"]
    assert ner.extract_entities(FakeNLP(), text, labels=["MONEY"]) == []


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t"])
def test_empty_or_blank_text_has_no_entities(text):
    assert ner.extract_entities(FakeNLP(), text) == []


# ---------- reading files ----------
def test_read_text_keeps_line_endings_so_offsets_match_the_file(tmp_path):
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"Hello\r\nApple is here.\r\n")
    text = ner.read_text(path)
    assert text == "Hello\r\nApple is here.\r\n"
    ent = ner.extract_entities(FakeNLP(), text)[0]
    assert text[ent.start:ent.end] == "Apple" and ent.start == 7


def test_read_text_strips_bom(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfApple")
    assert ner.read_text(path) == "Apple"


def test_read_text_unicode(tmp_path):
    path = tmp_path / "u.txt"
    path.write_text("Café Apple 東京", encoding="utf-8")
    assert ner.read_text(path) == "Café Apple 東京"


def test_read_text_bad_encoding_gives_helpful_error(tmp_path):
    path = tmp_path / "latin.txt"
    path.write_bytes("caf\xe9".encode("latin-1"))
    with pytest.raises(ValueError, match="--encoding"):
        ner.read_text(path)
    assert ner.read_text(path, "latin-1") == "café"


def test_collect_input_files_expands_folders_and_removes_duplicates(tmp_path):
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "notes.md").write_text("x")
    single = tmp_path / "c.dat"
    single.write_text("x")
    files = ner.collect_input_files([str(tmp_path), str(single), str(tmp_path / "a.txt")])
    assert [f.name for f in files] == ["a.txt", "b.txt", "c.dat"]


def test_collect_input_files_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ner.collect_input_files([str(tmp_path / "missing.txt")])
    with pytest.raises(ValueError, match="no .txt files"):
        ner.collect_input_files([str(tmp_path)])


# ---------- output ----------
def test_process_file_structure(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("Alice met Apple.")
    result = ner.process_file(FakeNLP(), path)
    assert result == {
        "file": str(path), "characters": 16, "entity_count": 2,
        "entities": [{"text": "Alice", "label": "PERSON", "start": 0, "end": 5},
                     {"text": "Apple", "label": "ORG", "start": 10, "end": 15}],
    }


def test_build_output_counts_labels_sorted_by_frequency(tmp_path):
    (tmp_path / "a.txt").write_text("Apple Microsoft London")
    (tmp_path / "b.txt").write_text("Alice Berlin Apple")
    out = ner.build_output("m", ner.process_files(FakeNLP(), [str(tmp_path)]), labels=["org", "gpe"])
    assert out["total_entities"] == 6 and out["model"] == "m"
    assert out["label_counts"] == {"ORG": 3, "GPE": 2, "PERSON": 1}
    assert list(out["label_counts"]) == ["ORG", "GPE", "PERSON"]
    assert out["label_filter"] == ["ORG", "GPE"] and len(out["files"]) == 2


def test_write_json_creates_folders_and_keeps_unicode(tmp_path):
    path = tmp_path / "deep" / "dir" / "out.json"
    ner.write_json({"text": "Café 東京", "n": 1}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"text": "Café 東京", "n": 1}
    assert "東京" in path.read_text(encoding="utf-8")            # not escaped to \uXXXX


# ---------- load_model ----------
def test_load_model_without_spacy(monkeypatch):
    monkeypatch.setattr(ner, "spacy", None)
    with pytest.raises(RuntimeError, match="pip install spacy"):
        ner.load_model()


def test_load_model_missing_model_gives_download_command(monkeypatch):
    def fail(name):
        raise OSError("not found")

    monkeypatch.setattr(ner, "spacy", types.SimpleNamespace(load=fail))
    with pytest.raises(RuntimeError, match="python -m spacy download en_core_web_sm"):
        ner.load_model()


def test_load_model_returns_pipeline(monkeypatch):
    monkeypatch.setattr(ner, "spacy", types.SimpleNamespace(load=lambda name: ("pipeline", name)))
    assert ner.load_model("en_core_web_md") == ("pipeline", "en_core_web_md")


# ---------- command line ----------
@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(ner, "load_model", lambda name=ner.DEFAULT_MODEL: FakeNLP())


def test_cli_end_to_end(tmp_path, fake_model, capsys):
    src = tmp_path / "in.txt"
    src.write_text("Alice works at Apple in London.")
    out = tmp_path / "result" / "entities.json"
    assert cli.main([str(src), "-o", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total_entities"] == 3 and data["files"][0]["file"] == str(src)
    assert data["files"][0]["entities"][0] == {"text": "Alice", "label": "PERSON", "start": 0, "end": 5}
    assert "3 entities" in capsys.readouterr().err


def test_cli_prints_to_screen_with_dash(tmp_path, fake_model, capsys):
    src = tmp_path / "in.txt"
    src.write_text("Apple")
    assert cli.main([str(src), "-o", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["total_entities"] == 1


def test_cli_label_filter_and_compact(tmp_path, fake_model):
    src = tmp_path / "in.txt"
    src.write_text("Alice works at Apple in London.")
    out = tmp_path / "o.json"
    assert cli.main([str(src), "-o", str(out), "--labels", "GPE", "--compact"]) == 0
    text = out.read_text(encoding="utf-8")
    assert json.loads(text)["total_entities"] == 1 and "\n  " not in text


def test_cli_reports_errors_with_exit_code_1(tmp_path, fake_model, capsys):
    assert cli.main([str(tmp_path / "missing.txt"), "-o", str(tmp_path / "o.json")]) == 1
    assert "error:" in capsys.readouterr().err


def test_cli_reports_missing_model(tmp_path, monkeypatch, capsys):
    src = tmp_path / "in.txt"
    src.write_text("x")
    monkeypatch.setattr(ner, "spacy", types.SimpleNamespace(load=lambda n: (_ for _ in ()).throw(OSError())))
    assert cli.main([str(src)]) == 1
    assert "spacy download" in capsys.readouterr().err


def test_cli_defaults():
    a = cli.parse_args(["file.txt"])
    assert a.output == "entities.json" and a.model == "en_core_web_sm" and a.labels is None


# ---------- real spaCy model ----------
def _real_model_or_skip():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package(ner.DEFAULT_MODEL):
        pytest.skip("en_core_web_sm is not installed")
    return ner.load_model()


def test_real_model_finds_entities_with_consistent_offsets():
    nlp = _real_model_or_skip()
    text = "Apple is looking at buying U.K. startup for $1 billion. Tim Cook is in San Francisco."
    ents = ner.extract_entities(nlp, text)
    assert len(ents) >= 3
    assert all(text[e.start:e.end] == e.text and e.label.isupper() for e in ents)
    assert "Apple" in [e.text for e in ents]


def test_real_model_chunked_equals_unchunked_on_line_separated_text():
    nlp = _real_model_or_skip()
    text = "\n".join(["Tim Cook visited London.", "Microsoft is based in Redmond."] * 10)
    whole = as_tuples(ner.extract_entities(nlp, text))
    chunked = as_tuples(ner.extract_entities(nlp, text, chunk_size=80))
    assert whole == chunked
