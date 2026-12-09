from jira_nlp.data.clean import clean_text, clean_record


def test_clean_text_strips_markup_and_urls():
    raw = "See {code}x=1{code} and [the docs|http://example.com] by [~alice] at https://x.io"
    out = clean_text(raw)
    assert "x=1" not in out          # code block removed
    assert "http" not in out          # urls removed
    assert "~alice" not in out        # mention removed
    assert "the docs" in out          # link text kept


def test_clean_text_redacts_emails():
    out = clean_text("Reported to dev@spark.apache.org by jane.doe@example.co.uk today")
    assert "@" not in out
    assert out == "Reported to by today"


def test_clean_text_empty():
    assert clean_text(None) == ""
    assert clean_text("") == ""


def test_clean_record_drops_when_no_top_label():
    rec = {"key": "SPARK-1", "fields": {"summary": "hi", "components": [{"name": "rare"}]}}
    assert clean_record(rec, top_labels={"SQL"}, max_desc_chars=100) is None


def test_clean_record_keeps_and_builds_text():
    rec = {
        "key": "SPARK-2",
        "fields": {
            "summary": "Fix SQL join",
            "description": "a bug in {code}join{code} path",
            "components": [{"name": "SQL"}, {"name": "rare"}],
        },
    }
    row = clean_record(rec, top_labels={"SQL"}, max_desc_chars=100)
    assert row is not None
    assert row["project"] == "SPARK"
    assert row["components"] == ["SQL"]          # filtered to top labels
    assert row["labels_all"] == ["SQL", "rare"]  # original preserved
    assert "Fix SQL join" in row["text"]


def test_clean_dataset_end_to_end(tmp_path):
    import json
    from pathlib import Path

    from jira_nlp.data.clean import clean_dataset

    src = Path(__file__).resolve().parents[1] / "data" / "sample" / "raw_sample.jsonl"
    out = tmp_path / "clean.jsonl"
    stats = clean_dataset(src, out, out_csv=tmp_path / "clean.csv", top_n=5)

    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert stats["kept"] == len(rows) > 0
    assert stats["kept"] + stats["dropped"] == 60
    assert len(stats["label_distribution"]) <= 5      # only top-N labels survive
    assert all(r["components"] and r["text"] for r in rows)
    assert (tmp_path / "clean.csv").exists()
