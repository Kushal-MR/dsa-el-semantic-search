"""Exercise the offline web API and its boundaries through FastAPI TestClient."""

from pathlib import Path
import json
import sys
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient
from docx import Document
from pptx import Presentation
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python import server
from python.ingest import ingest


QUESTION = "how does the browser back button remember pages"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("server")
    notes = root / "Notes"
    output = root / "artifacts"
    ingest(notes, output)
    with TestClient(server.create_app(notes, output)) as connection:
        yield connection


def test_search(client):
    response = client.post("/search", json={"query": QUESTION})
    assert response.status_code == 200
    data = response.json()
    assert any(row["file"] == "DSA/Stacks.pdf" and row["page"] == 1 for row in data["results"][:3])
    assert data["stats"]["chunks_total"] == 6
    assert data["stats"]["distance_computations"] > 0
    assert data["stats"]["time_ms"] >= 0
    assert data["trace"][0]["event"] == "TRACE_ENTRY"
    assert not data["trace_truncated"]
    assert client.get("/").status_code == client.get("/web/").status_code == 200
    assert "How HNSW found them" in client.get("/").text


@pytest.mark.parametrize("fields", [
    {"query": ""}, {"query": " \t "}, {"query": "a" * 501},
    {"k": 0}, {"k": 21}, {"k": 1.5}, {"ef_search": 7}, {"ef_search": 513},
])
def test_search_validation(client, fields):
    assert client.post("/search", json={"query": QUESTION, **fields}).status_code == 422


@pytest.mark.parametrize("file", [
    "../outside.pdf", "DSA/../Stacks.pdf", "/DSA/Stacks.pdf", "C:/Notes/Stacks.pdf",
    "DSA\\..\\outside.pdf", "DSA/Stacks.pdf:stream",
])
def test_pdf_traversal(client, file):
    response = client.get("/pdf", params={"file": file, "page": 1})
    print(f"GET {response.request.url.raw_path.decode()} -> {response.status_code}")
    assert response.status_code == 400


def test_pdf_file(client):
    params = {"file": "DSA/Stacks.pdf", "page": 1}
    response = client.get("/pdf", params=params)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF-")
    assert client.get("/pdf", params={**params, "page": 0}).status_code == 422
    assert client.get("/pdf", params={**params, "file": "DSA/missing.pdf"}).status_code == 404


@pytest.mark.parametrize("file", [
    "../outside.html", "DSA/../Outline.htm", "/DSA/Outline.html", "C:/Notes/Outline.html",
    "DSA\\..\\outside.html", "DSA/Outline.html:stream",
])
def test_note_traversal(client, file):
    response = client.get("/note", params={"file": file})
    print(f"GET {response.request.url.raw_path.decode()} -> {response.status_code}")
    assert response.status_code == 400


def test_note_files(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "load_model", lambda: object())
    notes = tmp_path / "Notes"
    subject = notes / "DSA"
    subject.mkdir(parents=True)
    for name in ("Outline.html", "Outline.htm"):
        (subject / name).write_text("<h1>Local outline</h1>", encoding="utf-8")
    Document().save(subject / "Outline.docx")
    Presentation().save(subject / "Outline.pptx")
    with TestClient(server.create_app(notes_dir=notes, output_dir=tmp_path)) as connection:
        for name in ("Outline.html", "Outline.htm", "Outline.docx", "Outline.pptx"):
            response = connection.get("/note", params={"file": "DSA/" + name})
            assert response.status_code == 200
            assert response.content == (subject / name).read_bytes()
            if name.endswith((".html", ".htm")):
                assert response.headers["content-type"].startswith("text/html")
                assert "sandbox" in response.headers["content-security-policy"]
            else:
                assert "attachment" in response.headers["content-disposition"]
                assert response.content.startswith(b"PK")
        assert connection.get("/note", params={"file": "DSA/Missing.html"}).status_code == 404
        assert connection.get("/note", params={"file": "DSA/Outline.pdf"}).status_code == 400


def test_neighbours(client):
    response = client.get("/neighbours", params={"id": 2})
    assert response.status_code == 200
    rows = response.json()["neighbours"]
    assert response.json()["chunk"]["id"] == 2
    ids = [row["id"] for row in rows]
    assert ids and len(ids) == len(set(ids))
    assert all(0 <= node < 6 and node != 2 for node in ids)
    assert all(row["page"] >= 1 for row in rows)
    assert client.get("/neighbours", params={"id": 6}).status_code == 404


def test_galaxy(client):
    response = client.get("/galaxy")
    assert response.status_code == 200
    rows = response.json()
    assert len(rows) == client.get("/status").json()["chunks_total"]
    assert [row["id"] for row in rows] == list(range(len(rows)))
    assert all(0 <= row["x"] <= 1 and 0 <= row["y"] <= 1 for row in rows)
    assert {row["subject"] for row in rows} == {"DSA", "Physics"}
    assert any(row["x"] != rows[0]["x"] for row in rows)


def test_race(client):
    params = {"query": QUESTION, "k": 5, "ef_search": 64}
    response = client.post("/race", json=params)
    assert response.status_code == 200
    race = response.json()
    search = client.post("/search", json=params).json()
    assert race["hnsw"]["results"] == search["results"]
    assert race["trace"] == search["trace"]
    assert race["hnsw"]["distance_computations"] == search["stats"]["distance_computations"]
    visits = sum(step["event"] in ("TRACE_ENTRY", "TRACE_VISIT") for step in race["trace"])
    assert not race["trace_truncated"] and visits == race["hnsw"]["distance_computations"]
    assert race["brute_force"]["distance_computations"] == race["chunks_total"] == 6
    hnsw = {row["id"] for row in race["hnsw"]["results"]}
    exact = {row["id"] for row in race["brute_force"]["results"]}
    assert len(exact) == len(hnsw) == 5
    assert 0 <= race["recall"] <= 1
    assert race["recall"] == len(hnsw & exact) / len(exact)
    assert race["sets_match"] == (hnsw == exact)
    assert race["hnsw"]["time_ms"] >= 0 and race["brute_force"]["time_ms"] >= 0
    assert client.post("/race", json={**params, "k": 0}).status_code == 422


def test_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "load_model", lambda: object())
    with TestClient(server.create_app(output_dir=tmp_path)) as connection:
        response = connection.post("/search", json={"query": QUESTION})
        assert response.status_code == 503
        assert "Reindex" in response.json()["detail"]
        assert "Reindex" in connection.get("/status").json()["search_error"]


def test_reindex_concurrency(client, monkeypatch):
    started, release = Event(), Event()
    service = client.app.state.notes
    old_index, old_model = service.index, service.model
    path = service.output / "projection.json"
    prior = json.loads(path.read_text(encoding="utf-8"))
    sentinel = {point_id: [0, 0] for point_id in prior}
    path.write_text(json.dumps(sentinel), encoding="utf-8")

    def gated_ingest(*args, **kwargs):
        kwargs["progress"]("Waiting for the test")
        started.set()
        assert release.wait(15)
        return ingest(*args, **kwargs)

    monkeypatch.setattr(server, "ingest", gated_ingest)
    try:
        assert client.post("/reindex").status_code == 202
        assert started.wait(5)
        status = client.get("/status").json()
        assert status["status"] == "running" and status["phase"] == "Waiting for the test"
        assert client.post("/reindex").status_code == 409
        assert client.post("/search", json={"query": QUESTION}).status_code == 200
    finally:
        release.set()
    deadline = monotonic() + 20
    while monotonic() < deadline:
        status = client.get("/status").json()
        if status["status"] != "running":
            break
        sleep(0.05)
    assert status["status"] == "ready"
    assert service.index is not old_index and service.model is old_model
    regenerated = json.loads(path.read_text(encoding="utf-8"))
    assert regenerated != sentinel
    assert {str(row["id"]): [row["x"], row["y"]] for row in client.get("/galaxy").json()} == regenerated
    assert client.post("/search", json={"query": QUESTION}).status_code == 200
