"""Serve offline note search and replay on the local machine."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter, time

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .config import NotesConfig, load_config
from .ingest import (DEFAULT_NOTES, DEFAULT_OUTPUT, PROJECT_ROOT, embed, extract_file, ingest,
                     list_note_files, load_manifest, load_model, write_manifest)
from .hnsw_wrapper import HNSWIndex, brute_force_search
from .projection import load_projection, project
from .query_cli import load_index_bundle
from .watcher import ChangeDetector


LOGGER = logging.getLogger("uvicorn.error")
TRACE_CAP = 20_000
# Rebuild the graph without tombstones once this share of nodes is deleted.
COMPACT_RATIO = 0.25
NOTE_TYPES = {
    ".html": "text/html", ".htm": "text/html",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20, strict=True)
    ef_search: int = Field(default=32, ge=8, le=512, strict=True)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Enter a search question")
        return value.strip()


class NotesService:
    def __init__(self, notes, output, config=None):
        self.config = config or NotesConfig(notes_dir=Path(notes), watch_seconds=0)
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
        # Live updates: the manifest maps each indexed file to its fingerprint and chunk IDs.
        self.manifest = None
        self.detector = ChangeDetector()
        self.updating = False
        self.revision = 0
        self.activity = deque(maxlen=30)
        self.levels = (None, [])
        self.stop = Event()
        self.watcher = None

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
        if self.config.watch_seconds > 0:
            self.watcher = Thread(target=self.watch, name="notes-watcher", daemon=True)
            self.watcher.start()
            LOGGER.info("Watching %s every %.0f s", self.notes, self.config.watch_seconds)

    def reload(self, *, require_views=False):
        index, metadata = load_index_bundle(self.output)
        manifest = load_manifest(self.output)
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
            self.manifest = manifest
            self.index_error = None
            self.revision += 1
            if old is not None:
                old.close()

    def close(self):
        self.stop.set()
        if self.watcher:
            self.watcher.join(timeout=5)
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

    def live_ids(self):
        return np.array([row["id"] for row in self.metadata if not row.get("deleted")],
                        dtype=np.intc)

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
                "stats": {"chunks_total": len(self.metadata) - self.index.deleted_count,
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
                     "y": self.points[str(row["id"])][1]}
                    for row in self.metadata if not row.get("deleted")]

    def race(self, request):
        query = self.query_vector(request.query)
        with self.lock:
            self.require_views()
            # Time the regular C search and collect the animation trace separately.
            ids, distances, stats = self.index.search(query, request.k, request.ef_search)
            _, _, _, trace, truncated = self.index.search_trace(
                query, request.k, request.ef_search, trace_cap=TRACE_CAP)
            # Brute force scans only live chunks, then maps positions back to chunk IDs.
            live = self.live_ids()
            positions, exact_distances, exact_stats = brute_force_search(
                np.ascontiguousarray(self.vectors[live]), query, request.k)
            exact = live[positions]
            expected, actual = set(exact), set(ids)
            return {
                "hnsw": {"results": self.results(ids, distances),
                         "distance_computations": stats["distance_computations"],
                         "time_ms": stats["time_us"] / 1000},
                "brute_force": {"results": self.results(exact, exact_distances),
                                "distance_computations": exact_stats["distance_computations"],
                                "time_ms": exact_stats["time_us"] / 1000},
                "chunks_total": len(live),
                "sets_match": actual == expected,
                "recall": len(actual & expected) / len(expected) if expected else 1.0,
                "trace": trace,
                "trace_truncated": truncated,
            }

    def neighbours(self, node):
        with self.lock:
            self.require_index()
            if node >= len(self.metadata) or self.metadata[node].get("deleted"):
                raise HTTPException(404, "Chunk ID not found")
            return {"chunk": self.metadata[node],
                    "neighbours": [self.metadata[int(i)] for i in self.index.neighbours(node)
                                   if not self.metadata[int(i)].get("deleted")]}

    def layer_counts(self):
        """Nodes per HNSW layer, cached until the index changes."""
        if self.levels[0] != self.revision:
            self.levels = (self.revision, self.index.level_counts() if self.index else [])
        return self.levels[1]

    def status(self):
        with self.lock:
            deleted = self.index.deleted_count if self.index else 0
            return {"status": self.reindex_state, "phase": self.phase,
                    "error": self.reindex_error,
                    "chunks_total": len(self.metadata) - deleted,
                    "search_error": self.index_error or self.model_error,
                    "revision": self.revision, "updating": self.updating,
                    "watching": self.watcher is not None and self.manifest is not None,
                    "files_total": len(self.manifest or {}),
                    "subjects": sorted({row["subject"] for row in self.metadata
                                        if not row.get("deleted")}),
                    "tombstones": deleted, "layers": self.layer_counts(),
                    "activity": list(self.activity)}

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
            start = perf_counter()
            stats = ingest(self.notes, self.output, encoder=self.encode,
                           progress=self.progress, log=LOGGER.info, config=self.config)
            self.progress("Loading the new index")
            self.reload(require_views=True)
            self.log_activity("rebuilt", f"{len(self.manifest or {})} files", stats.chunks,
                              perf_counter() - start)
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


    # ---- Live updates -------------------------------------------------------

    def log_activity(self, kind, file, chunks, seconds, detail=""):
        event = {"time": time(), "kind": kind, "file": file, "chunks": chunks,
                 "seconds": round(seconds, 2), "detail": detail}
        with self.lock:
            self.activity.appendleft(event)
        LOGGER.info("Live update: %s %s (%d chunks, %.2f s) %s", kind, file, chunks, seconds,
                    detail)

    def watch(self):
        while not self.stop.wait(self.config.watch_seconds):
            try:
                self.check_folder()
            except Exception:
                LOGGER.exception("Folder check failed")

    def check_folder(self):
        with self.lock:
            if (self.manifest is None or self.index is None or self.model is None
                    or self.reindex_state == "running" or self.updating):
                return
            indexed = {name: (row["size"], row["mtime_ns"])
                       for name, row in self.manifest.items()}
        if not self.notes.is_dir():
            return
        files, _ = list_note_files(self.notes, self.config)
        current = {name: (size, mtime) for name, (_, size, mtime) in files.items()}
        added, changed, removed = self.detector.detect(current, indexed)
        if added or changed or removed:
            with self.lock:
                self.updating = True
            self.worker.submit(self.run_update, added, changed, removed, files)

    def run_update(self, added, changed, removed, files):
        """Insert new files into the live graph and tombstone removed or edited ones."""
        try:
            self.apply_update(added, changed, removed, files)
        except Exception as exc:
            LOGGER.exception("Live update failed")
            self.log_activity("error", ", ".join(added + changed + removed)[:120], 0, 0, str(exc))
        finally:
            with self.lock:
                self.updating = False

    def apply_update(self, added, changed, removed, files):
        # 1. Read and embed new text outside the lock, so searches keep working.
        extracted = {}
        for name in added + changed:
            start = perf_counter()
            path = files[name][0]
            try:
                texts, rows = extract_file(path, name, log=LOGGER.info)
                vectors = self.encode(texts) if texts else None
            except Exception as exc:
                self.log_activity("error", name, 0, perf_counter() - start, str(exc))
                continue
            extracted[name] = (texts, rows, vectors, perf_counter() - start)

        with self.lock:
            index, metadata, manifest = self.index, self.metadata, self.manifest
            # 2. Tombstone the old chunks of removed and edited files.
            for name in removed + changed:
                entry = manifest.pop(name, None)
                if entry is None:
                    continue
                start = perf_counter()
                for node in entry["ids"]:
                    index.mark_deleted(node)
                    metadata[node]["deleted"] = True
                if name in removed:
                    self.activity_locked("removed", name, len(entry["ids"]),
                                         perf_counter() - start)
            # 3. Insert the new chunks; IDs continue from the end of the arrays.
            vectors = self.vectors
            for name, (texts, rows, new, seconds) in extracted.items():
                start = perf_counter()
                ids = index.add_batch(new) if texts else np.empty(0, dtype=np.intc)
                for node, row in zip(ids.tolist(), rows):
                    metadata.append(dict(id=node, **row))
                if texts:
                    vectors = np.concatenate([vectors, new])
                _, size, mtime = files[name]
                manifest[name] = {"size": size, "mtime_ns": mtime, "ids": ids.tolist()}
                self.activity_locked("changed" if name in changed else "added", name, len(ids),
                                     seconds + perf_counter() - start)
            # 4. Recompute the 2D map and save everything to disk.
            self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
            self.points = project(self.vectors)
            self.persist_locked()
            self.revision += 1
            ratio = index.deleted_count / max(1, index.count)
        if ratio > COMPACT_RATIO:
            self.compact()

    def activity_locked(self, kind, file, chunks, seconds, detail=""):
        self.activity.appendleft({"time": time(), "kind": kind, "file": file, "chunks": chunks,
                                  "seconds": round(seconds, 2), "detail": detail})
        LOGGER.info("Live update: %s %s (%d chunks, %.2f s)", kind, file, chunks, seconds)

    def compact(self):
        """Rebuild the graph from live vectors only. Embeddings are reused, not recomputed."""
        start = perf_counter()
        with self.lock:
            live = self.live_ids()
            vectors = np.ascontiguousarray(self.vectors[live])
            rows = [self.metadata[int(node)] for node in live]
            manifest = self.manifest
            removed = self.index.deleted_count
        new_id = {int(old): new for new, old in enumerate(live)}
        index = HNSWIndex.create(vectors.shape[1], "cosine", 16, 200, 42)
        index.add_batch(vectors)
        metadata = [{**row, "id": new_id[row["id"]]} for row in rows]
        manifest = {name: {**entry, "ids": [new_id[i] for i in entry["ids"]]}
                    for name, entry in manifest.items()}
        with self.lock:
            old, self.index = self.index, index
            self.metadata, self.vectors, self.manifest = metadata, vectors, manifest
            self.points = project(vectors)
            self.persist_locked()
            self.revision += 1
            old.close()
            self.activity_locked("compacted", f"{removed} tombstones removed", len(metadata),
                                 perf_counter() - start)

    def persist_locked(self):
        """Write all artifacts to a staging folder, then swap them in together."""
        self.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.output) as staging:
            stage = Path(staging)
            np.save(stage / "vectors.npy", self.vectors, allow_pickle=False)
            (stage / "meta.json").write_text(
                json.dumps(self.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (stage / "projection.json").write_text(
                json.dumps(self.points, separators=(",", ":")) + "\n", encoding="utf-8")
            self.index.save(stage / "index.bin")
            write_manifest(stage / "manifest.json", self.manifest)
            for name in ("vectors.npy", "meta.json", "index.bin", "projection.json",
                         "manifest.json"):
                (stage / name).replace(self.output / name)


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


def load_benchmarks(folder=PROJECT_ROOT / "bench" / "results"):
    """Summarise the checked-in SIFT runs: the smallest efSearch reaching 98% recall."""
    import csv
    rows = []
    for name in ("sift_100k.csv", "sift_1m.csv"):
        path = folder / name
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as source:
            table = list(csv.DictReader(source))
        brute = next((r for r in table if r["method"] == "brute_force"), None)
        graph = [r for r in table if r["method"] == "HNSW" and float(r["recall_at_10"]) >= 0.98]
        if not brute or not graph:
            continue
        best = min(graph, key=lambda r: int(r["ef_search"]))
        rows.append({"n": int(best["n"]), "brute_ms": float(brute["avg_us_per_query"]) / 1000,
                     "hnsw_ms": float(best["avg_us_per_query"]) / 1000,
                     "recall": float(best["recall_at_10"]),
                     "checked": float(best["avg_evaluations_per_query"]) / int(best["n"]),
                     "ef_search": int(best["ef_search"])})
    return rows


def create_app(notes_dir=DEFAULT_NOTES, output_dir=DEFAULT_OUTPUT, config=None):
    @asynccontextmanager
    async def lifespan(app):
        service = NotesService(notes_dir, output_dir, config)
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

    @app.get("/benchmarks")
    def benchmarks():
        return load_benchmarks()

    @app.get("/status")
    def status():
        return app.state.notes.status()

    web = PROJECT_ROOT / "web"
    app.mount("/web", StaticFiles(directory=web, html=True), name="web")
    app.mount("/", StaticFiles(directory=web, html=True), name="home")
    return app


if __name__ == "__main__":
    import uvicorn

    settings = load_config()
    uvicorn.run(create_app(settings.notes_dir, DEFAULT_OUTPUT, settings),
                host="127.0.0.1", port=8000)
