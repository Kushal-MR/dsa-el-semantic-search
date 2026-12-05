"""Serve offline note search and replay on the local machine."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path, PureWindowsPath
from threading import Lock
from time import perf_counter

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .ingest import DEFAULT_NOTES, DEFAULT_OUTPUT, PROJECT_ROOT, embed, ingest, load_model
from .hnsw_wrapper import brute_force_search
from .projection import load_projection
from .query_cli import load_index_bundle


LOGGER = logging.getLogger("uvicorn.error")
TRACE_CAP = 20_000
NOTE_TYPES = {
    ".html": "text/html", ".htm": "text/html",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20, strict=True)
    ef_search: int = Field(default=64, ge=8, le=512, strict=True)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Enter a search question")
        return value.strip()


class NotesService:
    def __init__(self, notes, output):
        self.notes = Path(notes).resolve()
        self.output = Path(output)
        self.lock = Lock()
        self.model_lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reindex")
        self.model = None
        self.index = None
        self.metadata = []
        self.vectors = None
        self.points = None
        self.views_error = None
        self.model_error = None
        self.index_error = None
        self.reindex_state = "idle"
        self.phase = "Idle"
        self.reindex_error = None

    def start(self):
        start = perf_counter()
        try:
            self.reload()
        except (OSError, ValueError) as exc:
            self.index_error = "Notes index unavailable. Run ingest or select Reindex."
            LOGGER.warning("%s (%s)", self.index_error, exc)
        LOGGER.info("Index and metadata startup: %.3f s (%d chunks)",
                    perf_counter() - start, len(self.metadata))
        start = perf_counter()
        try:
            self.model = load_model()
        except Exception:
            self.model_error = "Embedding model unavailable. Run python -m python.ingest --download-model."
            LOGGER.exception("Unable to load the cached embedding model")
        LOGGER.info("Embedding model startup: %.3f s (%s)", perf_counter() - start,
                    "ready" if self.model else "unavailable")

    def reload(self, *, require_views=False):
        index, metadata = load_index_bundle(self.output)
        vectors = points = None
        views_error = None
        try:
            vectors = np.load(self.output / "vectors.npy", allow_pickle=False)
            if not isinstance(vectors, np.ndarray) or vectors.shape != (index.count, index.dim) or (
                vectors.dtype != np.float32 or not vectors.flags.c_contiguous
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Stored vectors do not match the notes index")
            points = load_projection(self.output / "projection.json", vectors)
        except (OSError, ValueError) as exc:
            if require_views:
                index.close()
                raise
            views_error = "Galaxy and Race data unavailable. Select Reindex notes."
            vectors = points = None
            LOGGER.warning("%s (%s)", views_error, exc)
        with self.lock:
            old, self.index = self.index, index
            self.metadata = metadata
            self.vectors, self.points, self.views_error = vectors, points, views_error
            self.index_error = None
            if old is not None:
                old.close()

    def close(self):
        self.worker.shutdown(wait=True)
        if self.index is not None:
            self.index.close()

    def encode(self, texts):
        with self.model_lock:
            return embed(self.model, texts)

    def require_index(self):
        if self.index is None:
            raise HTTPException(503, self.index_error)

    def query_vector(self, question):
        with self.lock:
            self.require_index()
        if self.model_error:
            raise HTTPException(503, self.model_error)
        return self.encode([question])[0]

    def results(self, ids, distances):
        return [{**self.metadata[int(node)], "dist": float(distance)}
                for node, distance in zip(ids, distances)]

    def search(self, request):
        query = self.query_vector(request.query)
        with self.lock:
            ids, distances, stats, trace, truncated = self.index.search_trace(
                query, request.k, request.ef_search, trace_cap=TRACE_CAP)
            return {
                "results": self.results(ids, distances),
                "stats": {"chunks_total": len(self.metadata),
                          "distance_computations": stats["distance_computations"],
                          "time_ms": stats["time_us"] / 1000},
                "trace": trace,
                "trace_truncated": truncated,
            }

    def require_views(self):
        self.require_index()
        if self.views_error:
            raise HTTPException(503, self.views_error)

    def galaxy(self):
        with self.lock:
            self.require_views()
            return [{"id": row["id"], "subject": row["subject"], "file": row["file"],
                     "page": row["page"], "location": row.get("location", row["page"]),
                     "format": row.get("format", "pdf"), "section": row.get("section", ""),
                     "x": self.points[str(row["id"])][0],
                     "y": self.points[str(row["id"])][1]} for row in self.metadata]

    def race(self, request):
        query = self.query_vector(request.query)
        with self.lock:
            self.require_views()
            # Time the regular C search and collect the animation trace separately.
            ids, distances, stats = self.index.search(query, request.k, request.ef_search)
            _, _, _, trace, truncated = self.index.search_trace(
                query, request.k, request.ef_search, trace_cap=TRACE_CAP)
            exact, exact_distances, exact_stats = brute_force_search(self.vectors, query, request.k)
            expected, actual = set(exact), set(ids)
            return {
                "hnsw": {"results": self.results(ids, distances),
                         "distance_computations": stats["distance_computations"],
                         "time_ms": stats["time_us"] / 1000},
                "brute_force": {"results": self.results(exact, exact_distances),
                                "distance_computations": exact_stats["distance_computations"],
                                "time_ms": exact_stats["time_us"] / 1000},
                "chunks_total": len(self.metadata),
                "sets_match": actual == expected,
                "recall": len(actual & expected) / len(expected) if expected else 1.0,
                "trace": trace,
                "trace_truncated": truncated,
            }

    def neighbours(self, node):
        with self.lock:
            self.require_index()
            if node >= len(self.metadata):
                raise HTTPException(404, "Chunk ID not found")
            return {"chunk": self.metadata[node],
                    "neighbours": [self.metadata[int(i)] for i in self.index.neighbours(node)]}

    def status(self):
        with self.lock:
            return {"status": self.reindex_state, "phase": self.phase,
                    "error": self.reindex_error, "chunks_total": len(self.metadata),
                    "search_error": self.index_error or self.model_error}

    def start_reindex(self):
        with self.lock:
            if self.reindex_state == "running":
                raise HTTPException(409, "Reindex already running")
            if self.model_error:
                raise HTTPException(503, self.model_error)
            self.reindex_state, self.phase = "running", "Queued"
            self.reindex_error = None
            self.worker.submit(self.run_reindex)
        return {"status": "running", "phase": "Queued"}

    def progress(self, phase):
        with self.lock:
            self.phase = phase

    def run_reindex(self):
        try:
            stats = ingest(self.notes, self.output, encoder=self.encode,
                           progress=self.progress, log=LOGGER.info)
            self.progress("Loading the new index")
            self.reload(require_views=True)
            LOGGER.info("Reindex complete: PDFs=%d pages=%d skipped_pages=%d chunks=%d "
                        "embedding_s=%.6f index_build_s=%.6f",
                        stats.pdfs, stats.pages, stats.skipped_pages, stats.chunks,
                        stats.embedding_s_per_chunk * stats.chunks, stats.index_build_s)
            LOGGER.info("Reindex formats: %s", json.dumps({
                "files": stats.files_by_format, "chunks": stats.chunks_by_format,
                "unsupported": stats.unsupported,
            }, ensure_ascii=False))
        except Exception as exc:
            LOGGER.exception("Reindex failed")
            with self.lock:
                self.reindex_state, self.phase = "error", "Reindex failed"
                self.reindex_error = str(exc)
        else:
            with self.lock:
                self.reindex_state, self.phase = "ready", "Index updated"


def resolve_note_path(root, name, extensions, kind):
    windows = PureWindowsPath(name)
    parts = name.split("/")
    if "\\" in name or windows.drive or windows.root or any(
        part in ("", ".", "..") or ":" in part for part in parts
    ):
        raise HTTPException(400, f"Use a relative {kind} path inside Notes/")
    try:
        path = root.joinpath(*parts).resolve()
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(400, f"Invalid {kind} path") from None
    if not path.is_relative_to(root) or path.suffix.lower() not in extensions:
        raise HTTPException(400, f"Use a relative {kind} path inside Notes/")
    if not path.is_file():
        raise HTTPException(404, f"{kind} not found")
    return path


def notes_pdf(root, name):
    path = resolve_note_path(root, name, {".pdf"}, "PDF")
    return FileResponse(path, media_type="application/pdf", headers={"Content-Disposition": "inline"})


def serve_note(root, name):
    path = resolve_note_path(root, name, NOTE_TYPES, "note")
    media = NOTE_TYPES[path.suffix.lower()]
    headers = {"X-Content-Type-Options": "nosniff"}
    if media == "text/html":
        # Uploaded HTML is viewable as a document without running on the API's origin.
        headers["Content-Security-Policy"] = (
            "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
            "base-uri 'none'; form-action 'none'"
        )
        return FileResponse(path, media_type=media, headers=headers)
    return FileResponse(path, media_type=media, filename=path.name, headers=headers)


def create_app(notes_dir=DEFAULT_NOTES, output_dir=DEFAULT_OUTPUT):
    @asynccontextmanager
    async def lifespan(app):
        service = NotesService(notes_dir, output_dir)
        app.state.notes = service
        try:
            service.start()
            yield
        finally:
            service.close()

    app = FastAPI(title="Study Notes", lifespan=lifespan,
                  telemetry={"tracing": False, "metrics": False, "logs": False,
                             "auto_configure": False})

    @app.post("/search")
    def search(request: SearchRequest):
        return app.state.notes.search(request)

    @app.get("/galaxy")
    def galaxy():
        return app.state.notes.galaxy()

    @app.post("/race")
    def race(request: SearchRequest):
        return app.state.notes.race(request)

    @app.get("/pdf")
    def pdf(file: str, page: int = Query(default=1, ge=1)):
        return notes_pdf(app.state.notes.notes, file)

    @app.get("/note")
    def note(file: str):
        return serve_note(app.state.notes.notes, file)

    @app.get("/neighbours")
    def neighbours(id: int = Query(ge=0)):
        return app.state.notes.neighbours(id)

    @app.post("/reindex", status_code=202)
    def reindex():
        return app.state.notes.start_reindex()

    @app.get("/status")
    def status():
        return app.state.notes.status()

    web = PROJECT_ROOT / "web"
    app.mount("/web", StaticFiles(directory=web, html=True), name="web")
    app.mount("/", StaticFiles(directory=web, html=True), name="home")
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
