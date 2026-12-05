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
    from .hnsw_wrapper import HNSWIndex
    from .note_formats import EXTRACTORS, SUBJECT_MAP, UNSUPPORTED, chunk_page
    from .projection import write_projection
    from .sample_notes import create_samples
else:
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


def read_notes(notes, stats, log):
    texts, metadata = [], []
    for path in sorted(notes.rglob("*")):
        extension = path.suffix[1:].lower()
        if (extension not in EXTRACTORS and extension not in UNSUPPORTED) or not path.is_file():
            continue
        relative = path.relative_to(notes)
        if any(part.startswith((".", "~$")) for part in relative.parts):
            continue
        name = relative.as_posix()
        if extension in UNSUPPORTED:
            stats.unsupported.append(name)
            log(f"unsupported: {name}")
            continue
        format_name = "html" if extension in {"html", "htm"} else extension
        stats.files_by_format[format_name] += 1
        stats.pdfs += format_name == "pdf"
        folder = relative.parts[0] if len(relative.parts) > 1 else "Unsorted"
        subject = SUBJECT_MAP.get(folder, folder)
        for location, section, text in EXTRACTORS[extension](path):
            chunks = list(chunk_page(text)) if format_name in {"pdf", "pptx"} else [text]
            if format_name == "pdf":
                stats.pages += 1
                if not chunks:
                    stats.skipped_pages += 1
                    reason = "no text" if not text else "fewer than 20 words"
                    log(f"{name} page {location} skipped: {reason}")
            for chunk in chunks:
                metadata.append(dict(id=len(texts), subject=subject, file=name,
                                     format=format_name, location=location, section=section,
                                     page=location, snippet=chunk[:200]))
                stats.chunks_by_format[format_name] += 1
                texts.append(chunk)
    stats.chunks = len(texts)
    return texts, metadata


def load_model(*, download=False):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu", cache_folder=str(MODEL_CACHE),
                               local_files_only=not download)


def embed(model, texts, *, batch_size=32):
    vectors = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def ingest(notes=DEFAULT_NOTES, output=DEFAULT_OUTPUT, *, download=False, log=print,
           encoder=None, progress=None):
    notes, output = Path(notes), Path(output)
    if progress:
        progress("Extracting notes")
    if not notes.exists():
        create_samples(notes)
    if not notes.is_dir():
        raise ValueError(f"Notes path is not a directory: {notes}")
    stats = IngestStats()
    texts, metadata = read_notes(notes, stats, log)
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
        for name in ("vectors.npy", "meta.json", "index.bin", "projection.json"):
            (stage / name).replace(output / name)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes-dir", type=Path, default=DEFAULT_NOTES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download-model", action="store_true",
                        help="allow a one-time download of all-MiniLM-L6-v2")
    args = parser.parse_args()
    try:
        stats = ingest(args.notes_dir, args.output_dir, download=args.download_model)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"PDFs={stats.pdfs} pages={stats.pages} skipped_pages={stats.skipped_pages} chunks={stats.chunks}")
    print(f"model_load_s={stats.model_load_s:.6f} "
          f"embedding_ms_per_chunk={stats.embedding_s_per_chunk * 1000:.6f} "
          f"index_build_s={stats.index_build_s:.6f}")


if __name__ == "__main__":
    main()
