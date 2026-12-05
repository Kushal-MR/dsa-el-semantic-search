"""Live updates: adding, editing and deleting note files changes the index without a rebuild."""

from pathlib import Path
import shutil
import sys
from time import monotonic, sleep

from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python import server
from python.config import NotesConfig
from python.ingest import ingest
from python.query_cli import load_index_bundle
from python.watcher import ChangeDetector


def write_pdf(path, heading, body):
    from reportlab.pdfgen.canvas import Canvas
    from textwrap import wrap
    pdf = Canvas(str(path))
    pdf.drawString(58, 760, heading)
    text = pdf.beginText(58, 730)
    for line in wrap(body, 80):
        text.textLine(line)
    pdf.drawText(text)
    pdf.save()


QUEUE = ("Queues and printer jobs", "A queue is a first-in, first-out structure. A printer "
         "spooler keeps print jobs in a queue: the job sent first is printed first. Enqueue adds "
         "a job at the rear and dequeue removes the job at the front. Circular queues reuse the "
         "array slots freed by dequeue, so the spooler never runs out of room while it has space.")


def test_detector_waits_for_stable_files():
    detector = ChangeDetector()
    assert detector.detect({"a.pdf": (1, 1)}, {}) == ([], [], [])        # first scan
    assert detector.detect({"a.pdf": (2, 2)}, {}) == ([], [], [])        # still growing
    assert detector.detect({"a.pdf": (2, 2)}, {}) == (["a.pdf"], [], [])
    indexed = {"a.pdf": (2, 2), "b.pdf": (5, 5)}
    # b.pdf was missing in two scans in a row, so it counts as removed; the edit to a.pdf
    # has been seen only once, so it waits.
    assert detector.detect({"a.pdf": (3, 3)}, indexed) == ([], [], ["b.pdf"])
    assert detector.detect({"a.pdf": (3, 3)}, indexed) == ([], ["a.pdf"], ["b.pdf"])


def wait_for(client, kind, file, timeout=60):
    end = monotonic() + timeout
    while monotonic() < end:
        status = client.get("/status").json()
        if any(e["kind"] == kind and e["file"] == file for e in status["activity"]):
            return status
        sleep(0.2)
    raise AssertionError(f"no {kind} event for {file}: {status['activity']}")


@pytest.fixture()
def live(tmp_path):
    notes, output = tmp_path / "Notes", tmp_path / "artifacts"
    ingest(notes, output)
    config = NotesConfig(notes_dir=notes, watch_seconds=0.2)
    with TestClient(server.create_app(notes, output, config)) as client:
        yield client, notes, output


def test_add_edit_delete(live):
    client, notes, output = live
    before = client.get("/status").json()
    assert before["watching"] and before["chunks_total"] == 6 and before["files_total"] == 3

    # Add: the new chunk is inserted into the existing graph.
    write_pdf(notes / "DSA" / "Queues.pdf", *QUEUE)
    status = wait_for(client, "added", "DSA/Queues.pdf")
    assert status["chunks_total"] == 7 and status["files_total"] == 4
    top = client.post("/search", json={"query": "which print job is printed first"}).json()
    assert top["results"][0]["file"] == "DSA/Queues.pdf"
    race = client.post("/race", json={"query": "which print job is printed first"}).json()
    assert race["chunks_total"] == 7 and race["recall"] == 1.0

    # Delete: its chunks become tombstones and stop appearing in results.
    (notes / "DSA" / "Queues.pdf").unlink()
    status = wait_for(client, "removed", "DSA/Queues.pdf")
    assert status["chunks_total"] == 6 and status["tombstones"] == 1
    top = client.post("/search", json={"query": "which print job is printed first", "k": 20}).json()
    assert all(row["file"] != "DSA/Queues.pdf" for row in top["results"])
    assert all(p["file"] != "DSA/Queues.pdf" for p in client.get("/galaxy").json())
    race = client.post("/race", json={"query": "stack", "k": 20}).json()
    assert race["sets_match"] and len(race["brute_force"]["results"]) == 6

    # The saved index keeps the tombstones after a restart.
    index, metadata = load_index_bundle(output)
    with index:
        assert index.deleted_count == 1 and len(metadata) == 7


def test_compaction_after_many_deletes(live):
    client, notes, output = live
    shutil.rmtree(notes / "Physics")
    shutil.rmtree(notes / "DSA")
    status = wait_for(client, "compacted", "6 tombstones removed")
    assert status["tombstones"] == 0 and status["chunks_total"] == 0
    write_pdf(notes / "Queues.pdf", *QUEUE)       # root files are read as "Unsorted"
    status = wait_for(client, "added", "Queues.pdf")
    assert status["chunks_total"] == 1
    index, metadata = load_index_bundle(output)
    with index:
        assert index.count == 1 and metadata[0]["id"] == 0
