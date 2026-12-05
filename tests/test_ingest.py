"""Test page-aware chunking and the real local embedding/index round trip."""

import json
from pathlib import Path
import sys

from docx import Document
import numpy as np
from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.hnsw_wrapper import HNSWIndex
from python.ingest import IngestStats, chunk_page, ingest, load_model, read_notes
from python.projection import project
from python.query_cli import search_notes
from python.sample_notes import create_samples


def test_chunking():
    words = [f"word{i}" for i in range(430)]
    chunks = [chunk.split() for chunk in chunk_page(" ".join(words))]
    assert [len(chunk) for chunk in chunks] == [200, 200, 90]
    assert chunks[0][-30:] == chunks[1][:30]
    assert chunks[1][-30:] == chunks[2][:30]
    assert list(chunk_page(" ".join(words[:19]))) == []
    assert list(chunk_page("")) == []


def test_degenerate_projection():
    assert project(np.empty((0, 3), dtype=np.float32)) == {}
    assert project(np.ones((1, 3), dtype=np.float32)) == {"0": [0.5, 0.5]}
    assert project(np.array([[0], [2], [4]], dtype=np.float32)) == {
        "0": [0.0, 0.5], "1": [0.5, 0.5], "2": [1.0, 0.5]
    }


def test_nested_pdfs_keep_the_top_level_subject(tmp_path):
    notes = tmp_path / "Notes"
    create_samples(notes)
    nested = notes / "DSA" / "Lab"
    nested.mkdir()
    (notes / "DSA" / "Stacks.pdf").rename(nested / "Stacks.pdf")
    stats = IngestStats()
    _, metadata = read_notes(notes, stats, lambda _: None)
    assert stats.pdfs == 3 and stats.pages == 7
    rows = [row for row in metadata if row["file"] == "DSA/Lab/Stacks.pdf"]
    assert [(row["subject"], row["page"]) for row in rows] == [("DSA", 1), ("DSA", 2)]


def test_multiformat_notes(tmp_path):
    notes = tmp_path / "Notes"
    nested = notes / "1" / "Week 1"
    nested.mkdir(parents=True)
    body = "A queue keeps pending tasks in order so the oldest request is handled first. " * 21
    html = (f"<nav>NAVMARKER</nav><script>SCRIPTMARKER</script>"
            f"<style>/* STYLEMARKER */ .invisible {{ display:none }}</style>"
            f"<h1>Queue <em>basics</em></h1><p>{body}</p>"
            f"<div hidden>HIDDENMARKER<h2>Hidden heading</h2></div>"
            f"<p aria-hidden='true'>ARIAMARKER</p><span style='display: none'>DISPLAYMARKER</span>"
            f"<p class='invisible'>CLASSMARKER</p>"
            f"<details><summary>Optional</summary><p>CLOSEDMARKER</p></details>"
            f"<h2>Scheduling</h2><p>{body[:140]}</p>")
    (nested / "Queues.html").write_text(html, encoding="utf-8")
    (nested / "Alias.htm").write_text(f"<h1>Alias</h1><p>{body[:160]}</p>", encoding="utf-8")

    doc = Document()
    doc.add_heading("Queue Table", level=1)
    doc.add_paragraph("The table below explains what goes into a queue and what comes out.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "ENQUEUE Adds work to the end of the list."
    table.cell(0, 1).text = "DEQUEUE Removes the oldest item for processing."
    doc.add_heading("Queue Review", level=2)
    doc.add_paragraph(body[:160])
    doc.save(nested / "Queues.docx")

    deck = Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[1])
    first.shapes.title.text = "Data structures"
    first.placeholders[1].text = "Breadth first search uses a queue of vertices."
    second = deck.slides.add_slide(deck.slide_layouts[1])
    second.shapes.title.text = "Traversal"
    second.placeholders[1].text = "Depth first follows branches until each branch ends."
    second.notes_slide.notes_text_frame.text = "SPEAKERNOTE Each algorithm tracks visited vertices."
    third = deck.slides.add_slide(deck.slide_layouts[1])
    third.shapes.title.text = "Scheduling"
    third.placeholders[1].text = body[:190]
    deck.save(nested / "Queues.pptx")

    for name in ("legacy.doc", "legacy.ppt", "~$temp.docx", ".temp.pptx"):
        (nested / name).touch()
    stats, messages = IngestStats(), []
    texts, metadata = read_notes(notes, stats, messages.append)
    assert [row["id"] for row in metadata] == list(range(len(texts)))
    assert {row["subject"] for row in metadata} == {"DSA"}
    assert stats.files_by_format == {"html": 2, "docx": 1, "pptx": 1}
    assert stats.unsupported == ["1/Week 1/legacy.doc", "1/Week 1/legacy.ppt"]
    assert messages == [f"unsupported: {name}" for name in stats.unsupported]
    assert all(row["page"] == row["location"] for row in metadata)

    def locations(name):
        return [(row["location"], row["section"]) for row in metadata if row["file"].endswith(name)]

    assert locations("Queues.html") == [(1, "Queue basics"), (2, "Queue basics"), (3, "Scheduling")]
    assert locations("Alias.htm") == [(1, "Alias")]
    assert locations("Queues.docx") == [(1, "Queue Table"), (2, "Queue Review")]
    assert locations("Queues.pptx") == [(1, "Data structures"), (3, "Scheduling")]
    joined = " ".join(texts)
    for marker in ("NAVMARKER", "SCRIPTMARKER", "STYLEMARKER", "HIDDENMARKER",
                   "ARIAMARKER", "DISPLAYMARKER", "CLASSMARKER", "CLOSEDMARKER"):
        assert marker not in joined
        assert all(marker not in row["snippet"] for row in metadata)
    assert "ENQUEUE" in joined and "DEQUEUE" in joined and "SPEAKERNOTE" in joined


def test_sample_ingest_and_browser_history(tmp_path):
    notes = tmp_path / "Notes"
    output = tmp_path / "artifacts"
    messages = []
    stats = ingest(notes, output, log=messages.append)
    assert (stats.pdfs, stats.pages, stats.skipped_pages, stats.chunks) == (3, 7, 1, 6)
    assert messages == ["Physics/Mechanics.pdf page 3 skipped: no text"]

    metadata = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    projection = json.loads((output / "projection.json").read_text(encoding="utf-8"))
    vectors = np.load(output / "vectors.npy", allow_pickle=False)
    assert vectors.shape == (6, 384) and vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert [row["id"] for row in metadata] == list(range(stats.chunks))
    assert set(projection) == {str(row["id"]) for row in metadata}
    assert all(0 <= value <= 1 for row in projection.values() for value in row)
    assert all(row["page"] > 0 and len(row["snippet"]) <= 200 for row in metadata)
    with HNSWIndex.load(output / "index.bin") as index:
        assert index.count == len(metadata)
        assert index.dim == vectors.shape[1]

    query = "how does the browser back button remember pages"
    results = search_notes(query, output, model=load_model())
    assert any(row["file"] == "DSA/Stacks.pdf" and row["page"] == 1
               for row, _ in results[:3])
