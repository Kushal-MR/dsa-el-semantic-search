"""Extract note chunks, encode them on CPU, and build a local cosine HNSW index."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

if __package__:
    from .config import NotesConfig, load_config
    from .hnsw_wrapper import HNSWIndex
    from .note_formats import EXTRACTORS, SUBJECT_MAP, UNSUPPORTED, chunk_page
    from .projection import write_projection
    from .sample_notes import create_samples
else:
    from config import NotesConfig, load_config
    from hnsw_wrapper import HNSWIndex
    from note_formats import EXTRACTORS, SUBJECT_MAP, UNSUPPORTED, chunk_page
    from projection import write_projection
    from sample_notes import create_samples


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CACHE = PROJECT_ROOT / ".cache" / "models"
DEFAULT_NOTES = PROJECT_ROOT / "Notes"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts"


@dataclass
class IngestStats:
    pdfs: int = 0
    pages: int = 0
    skipped_pages: int = 0
    chunks: int = 0
    model_load_s: float = 0.0
    embedding_s_per_chunk: float = 0.0
    index_build_s: float = 0.0
    files_by_format: dict = field(default_factory=Counter)
    chunks_by_format: dict = field(default_factory=Counter)
    unsupported: list = field(default_factory=list)
    failed: list = field(default_factory=list)


def list_note_files(notes, config=None):
    """Map each readable note (relative path) to (path, size, mtime_ns).

    Also returns the unsupported files found. size and mtime act as a cheap
    fingerprint: if either changes, the file is treated as edited.
    """
    config = config or NotesConfig()
    files, unsupported = {}, []
    for path in sorted(notes.rglob("*")):
        extension = path.suffix[1:].lower()
        if extension not in EXTRACTORS and extension not in UNSUPPORTED:
            continue
        relative = path.relative_to(notes)
        if not config.allows(relative) or not path.is_file():
            continue
        name = relative.as_posix()
        if extension in UNSUPPORTED:
            unsupported.append(name)
            continue
        info = path.stat()
        files[name] = (path, info.st_size, info.st_mtime_ns)
    return files, unsupported


def extract_file(path, name, stats=None, log=print):
    """Return (texts, metadata rows without IDs) for one note file."""
    extension = path.suffix[1:].lower()
    format_name = "html" if extension in {"html", "htm"} else extension
    parts = name.split("/")
    folder = parts[0] if len(parts) > 1 else "Unsorted"
    subject = SUBJECT_MAP.get(folder, folder)
    if stats:
        stats.files_by_format[format_name] += 1
        stats.pdfs += format_name == "pdf"
    texts, rows = [], []
    for location, section, text in EXTRACTORS[extension](path):
        chunks = list(chunk_page(text)) if format_name in {"pdf", "pptx"} else [text]
        if format_name == "pdf" and stats:
            stats.pages += 1
            if not chunks:
                stats.skipped_pages += 1
                reason = "no text" if not text else "fewer than 20 words"
                log(f"{name} page {location} skipped: {reason}")
        for chunk in chunks:
            rows.append(dict(subject=subject, file=name, format=format_name, location=location,
                             section=section, page=location, snippet=chunk[:200]))
            if stats:
                stats.chunks_by_format[format_name] += 1
            texts.append(chunk)
    return texts, rows


def read_notes(notes, stats, log, config=None, manifest=None):
    """Extract every note. If manifest is a dict, fill it with each file's fingerprint and IDs."""
    files, unsupported = list_note_files(notes, config)
    for name in unsupported:
        stats.unsupported.append(name)
        log(f"unsupported: {name}")
    texts, metadata = [], []
    for name, (path, size, mtime) in files.items():
        try:
            file_texts, rows = extract_file(path, name, stats, log)
        except Exception as exc:  # one broken file must not stop the whole library
            log(f"{name} skipped: {exc}")
            stats.failed.append(name)
            continue
        first = len(texts)
        for row, text in zip(rows, file_texts):
            metadata.append(dict(id=len(texts), **row))
            texts.append(text)
        if manifest is not None:
            manifest[name] = {"size": size, "mtime_ns": mtime,
                              "ids": list(range(first, len(texts)))}
    stats.chunks = len(texts)
    return texts, metadata


def write_manifest(path, files):
    path.write_text(json.dumps({"version": 1, "files": files}, indent=1) + "\n",
                    encoding="utf-8")


def load_manifest(output):
    path = Path(output) / "manifest.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("files", {})


def load_model(*, download=False):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu", cache_folder=str(MODEL_CACHE),
                               local_files_only=not download)


def embed(model, texts, *, batch_size=32):
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def ingest(notes=DEFAULT_NOTES, output=DEFAULT_OUTPUT, *, download=False, log=print,
           encoder=None, progress=None, config=None):
    notes, output = Path(notes), Path(output)
    if progress:
        progress("Extracting notes")
    if not notes.exists():
        create_samples(notes)
    if not notes.is_dir():
        raise ValueError(f"Notes path is not a directory: {notes}")
    stats = IngestStats()
    manifest = {}
    texts, metadata = read_notes(notes, stats, log, config, manifest)
    if not texts:
        raise ValueError(f"No indexable note chunks found in {notes}")

    if encoder is None:
        start = perf_counter()
        model = load_model(download=download)
        stats.model_load_s = perf_counter() - start
        encoder = lambda chunks: embed(model, chunks)
    if progress:
        progress(f"Embedding {len(texts)} chunks")
    start = perf_counter()
    vectors = encoder(texts)
    stats.embedding_s_per_chunk = (perf_counter() - start) / len(texts)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        np.save(stage / "vectors.npy", vectors, allow_pickle=False)
        (stage / "meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
        if progress:
            progress("Projecting the Notes Galaxy")
        write_projection(stage / "projection.json", vectors)
        if progress:
            progress("Building the search index")
        start = perf_counter()
        with HNSWIndex.create(vectors.shape[1], "cosine", 16, 200, 42) as index:
            ids = index.add_batch(vectors)
            stats.index_build_s = perf_counter() - start
            if ids.tolist() != list(range(stats.chunks)) or index.count != stats.chunks:
                raise RuntimeError("Index IDs do not match metadata IDs")
            index.save(stage / "index.bin")
        write_manifest(stage / "manifest.json", manifest)
        for name in ("vectors.npy", "meta.json", "index.bin", "projection.json", "manifest.json"):
            (stage / name).replace(output / name)
    return stats


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-dir", type=Path, default=config.notes_dir)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download-model", action="store_true",
                        help="allow a one-time download of all-MiniLM-L6-v2")
    args = parser.parse_args()
    try:
        stats = ingest(args.notes_dir, args.output_dir, download=args.download_model,
                       config=config)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"PDFs={stats.pdfs} pages={stats.pages} skipped_pages={stats.skipped_pages} chunks={stats.chunks}")
    print("files by format:", dict(stats.files_by_format))
    if stats.unsupported or stats.failed:
        print("not read:", stats.unsupported + stats.failed)
    print(f"model_load_s={stats.model_load_s:.6f} "
          f"embedding_ms_per_chunk={stats.embedding_s_per_chunk * 1000:.6f} "
          f"index_build_s={stats.index_build_s:.6f}")


if __name__ == "__main__":
    main()
